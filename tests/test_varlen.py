"""
tests/test_varlen.py — tests of the variable-length study (Methods A and B).
Separate from tests/test_all.py, which is unchanged.

    python -m tests.test_varlen          (or python -m pytest tests/test_varlen.py -q)

Unit tests asked for: the length decode, the cap repair (never exceeds N_max), the
running-minimum step, greedy vs brute force on a tiny case, and "l = 4 everywhere
reproduces the old pipeline". The smoke tests print tensor shapes of one forward +
backward pass.
"""

import itertools

import torch
import torch.nn.functional as F

from common.channel import Realization, eval_generator
from common.tiny import tiny_bert_and_tokenizer
from tokenalloc.model import TokenAllocSystem
from tokenalloc.predictor import LossPredictor, exact, greedy, objective_of, running_min
from tokenalloc.varlen import (LEVELS, VarLenSystem, extended_realization, grid_costs, loss_grid,
                               nested_forward)
from tokenalloc.varlen_alloc import (ExtendedAllocator, cap_repair, decode_ext, forward, hard_lengths,
                                     objective, soft_level)


def _batch(tok, n=4):
    texts = ["the company expects sales growth next year", "net loss rose", "board governance risk",
             "emissions fell this quarter and employees shares rose"][:n]
    enc = tok(texts, padding=True, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"], torch.tensor([[0, 1, 2], [1, 0, 3], [2, 2, 1], [0, 1, 0]])[:n]


def _pair(J=8, Jmax=8):
    """A paper system with random weights and the variable-length system warm-started from it."""
    torch.manual_seed(0)
    bert, tok = tiny_bert_and_tokenizer()
    old = TokenAllocSystem(bert, {"use_channel": False}, J, Jmax).eval()
    torch.manual_seed(1)
    bert2, _ = tiny_bert_and_tokenizer()
    new = VarLenSystem(bert2, {"use_channel": False}, J, Jmax)
    new.warm_start(old.state_dict())
    return old, new.eval(), tok


# ── the noise grid with a symbol axis ────────────────────────────────────────

def test_extended_grid_prefix_is_paper_grid():
    for ch in ("AWGN", "Rayleigh"):
        g1, g2 = eval_generator(1234, ch, 0.0, 3), eval_generator(1234, ch, 0.0, 3)
        old = Realization((2, 3, 5, 4), ch, g1)
        new = extended_realization((2, 3, 5, 4), ch, g2)
        assert new.h.shape == (2, 3, 5, 8)
        assert torch.equal(new.h[..., :4], old.h) and torch.equal(new.n0[..., :4], old.n0)


# ── l = 4 everywhere reproduces the old pipeline ─────────────────────────────

def test_l4_reproduces_old_pipeline():
    old, new, tok = _pair()
    ids, am, _ = _batch(tok)
    with torch.no_grad():
        c1, t1 = old.encode(ids, am)
        c2, t2 = new.encode(ids, am)
        assert torch.allclose(t1, t2) and torch.allclose(c1, c2)
        for ch in ("AWGN", "Rayleigh"):
            snr = torch.tensor([-10.0, -2.0, 5.0, 15.0])
            k = torch.tensor([[1.0, 8.0, 3.0], [6.0, 5.0, 5.0], [2.0, 2.0, 7.0], [8.0, 8.0, 8.0]])
            a = old.transmit_decode(t1, snr, old.realization(4, ch, eval_generator(1234, ch, 0.0, 0)), k)
            b = new.transmit_decode_varlen(t2, snr, new.realization(4, ch, eval_generator(1234, ch, 0.0, 0)),
                                           k, torch.full_like(k, 4.0))
            for x, y in zip(a["logits"], b["logits"]):
                assert torch.allclose(x, y, atol=1e-5), (x - y).abs().max()
            assert torch.equal(a["symbols"], b["symbols"].to(a["symbols"].dtype))


def test_loss_grid_matches_transmission():
    """A grid cell is exactly the loss of sending that (k, l) on the same slots."""
    _, new, tok = _pair()
    ids, am, y = _batch(tok)
    with torch.no_grad():
        _, t = new.encode(ids, am)
        snr = torch.tensor([-5.0, 0.0, 5.0, 10.0])
        real = new.realization(4, "Rayleigh", eval_generator(1234, "Rayleigh", 0.0, 1))
        cw = {"sentiment": None, "fls": None, "esg": torch.tensor([1.0, 2.0, 0.5, 1.0])}
        ce, cor = loss_grid(new, t, y, snr, real, cw)
        assert ce.shape == (4, 3, 8, 4) and cor.shape == (4, 3, 8, 4)
        for kk, li in [(1, 0), (3, 2), (8, 3), (5, 1)]:
            k = torch.full((4, 3), float(kk))
            out = new.transmit_decode_varlen(t, snr, real, k, torch.full_like(k, float(LEVELS[li])))
            for i, n in enumerate(("sentiment", "fls", "esg")):
                ref = F.cross_entropy(out["logits"][i], y[:, i], weight=cw[n], reduction="none")
                assert torch.allclose(ce[:, i, kk - 1, li], ref, atol=1e-5)


def test_energy_per_sent_symbol_and_unsent_zero():
    _, new, tok = _pair()
    ids, am, _ = _batch(tok)
    with torch.no_grad():
        _, t = new.encode(ids, am)
        from common.channel import real_to_complex
        x = real_to_complex(new.ch_encoder(t))
        l = torch.tensor([[1.0, 2.0, 8.0]] * 4)
        pos = torch.arange(1, 9)
        on = (pos <= l.unsqueeze(-1)).float()[:, :, None, :]
        e = ((x.real ** 2 + x.imag ** 2) * on).sum(-1, keepdim=True) / on.sum(-1, keepdim=True)
        xs = x / torch.sqrt(e + 1e-8) * on
        sent_energy = ((xs.abs() ** 2) * on).sum(-1) / on.sum(-1)
        assert torch.allclose(sent_energy, torch.ones_like(sent_energy), atol=1e-4)
        # unsent symbols reach the decoder as exact zeros
        real = new.realization(4, "Rayleigh", eval_generator(9, "Rayleigh", 0.0, 0))
        captured = {}
        h = new.ch_decoder.register_forward_hook(lambda m, i, o: captured.setdefault("x", i[0]))
        new.decode_tokens(t, torch.zeros(4), real, l)
        h.remove()
        xin = captured["x"]                                     # [B, T, J, 16 + 4]
        re, im = xin[..., :8], xin[..., 8:16]
        assert torch.all(re[:, 0, :, 1:] == 0) and torch.all(im[:, 1, :, 2:] == 0)
        assert torch.all(xin[:, 2, :, 16:].argmax(-1) == 3)    # level one-hot: l = 8 -> level 3


# ── Method A: length decode and cap repair ───────────────────────────────────

def test_length_decode():
    m = soft_level(torch.tensor([-50.0, 0.0, 50.0]))
    assert torch.allclose(m, torch.tensor([0.0, 1.5, 3.0]), atol=1e-4)
    assert hard_lengths(torch.tensor([0.0, 0.49, 0.51, 1.6, 2.4, 2.6, 3.0])).tolist() == [1, 1, 2, 4, 4, 8, 8]
    # init: equal split across tasks, l = 4 for every task, whatever the priority
    torch.manual_seed(0)
    a = ExtendedAllocator(hidden=16, n_tasks=3, max_tokens=8, use_channel=False)
    for w in ([1 / 3] * 3, [0.8, 0.1, 0.1]):
        cs, ls = a(torch.randn(5, 16), torch.randn(5) * 10, torch.zeros(5, 3), torch.tensor([w] * 5))
        d = decode_ext(cs, ls, 64, torch.tensor([w] * 5))
        assert torch.all(d["l_hard"] == 4), d["l_hard"]
        assert torch.all(d["k_hard"] == d["k_hard"][:, :1]), d["k_hard"]
        assert torch.allclose(d["len_soft"], torch.full_like(d["len_soft"], 4.0), atol=0.05)
    # the length score is non-decreasing in the task's own priority (gain form)
    with torch.no_grad():
        a.len_gain_head.bias.fill_(0.5)
        a.len_head.bias.fill_(-1.0)
    x, s, oh = torch.randn(1, 16), torch.zeros(1), torch.zeros(1, 3)
    prev = None
    for wE in (0.1, 0.3, 0.5, 0.9):
        _, ls = a(x, s, oh, torch.tensor([[(1 - wE) / 2, (1 - wE) / 2, wE]]))
        if prev is not None:
            assert ls[0, 2] >= prev - 1e-6
        prev = ls[0, 2].item()


def test_cap_repair_never_exceeds():
    g = torch.Generator().manual_seed(0)
    lv = torch.tensor(LEVELS, dtype=torch.float32)
    for n_max in (3, 7, 16, 40, 64, 100):
        k = torch.randint(1, 9, (500, 3), generator=g).float()
        l = lv[torch.randint(0, 4, (500, 3), generator=g)]
        w = torch.distributions.Dirichlet(torch.ones(3)).sample((500,))
        k2, l2, rep = cap_repair(k, l, n_max, w)
        assert torch.all((k2 * l2).sum(-1) <= n_max)
        assert torch.all(k2 >= 1) and torch.all(k2 <= k) and torch.all(l2 <= l)
        assert torch.all(torch.isin(l2, lv))
        ok = (k * l).sum(-1) <= n_max
        assert torch.equal(rep, ~ok)
        assert torch.equal(k2[ok], k[ok]) and torch.equal(l2[ok], l[ok])          # feasible: untouched
    # the task using the most symbols loses first; one token if it has more than one, else halve l
    k2, l2, _ = cap_repair(torch.tensor([[8.0, 1.0, 2.0]]), torch.tensor([[8.0, 8.0, 4.0]]), 72, torch.full((1, 3), 1 / 3))
    assert k2.tolist() == [[7.0, 1.0, 2.0]] and l2.tolist() == [[8.0, 8.0, 4.0]]
    k2, l2, _ = cap_repair(torch.tensor([[1.0, 1.0, 1.0]]), torch.tensor([[8.0, 8.0, 8.0]]), 20, torch.tensor([[0.5, 0.2, 0.3]]))
    assert k2.tolist() == [[1.0, 1.0, 1.0]] and l2.tolist() == [[8.0, 4.0, 8.0]]    # tie: lowest priority (F) halves


# ── Method B: running minimum, greedy vs brute force ─────────────────────────

def test_running_min():
    torch.manual_seed(0)
    g = torch.rand(6, 3, 8, 4)
    r = running_min(g)
    assert torch.all(r[..., 1:, :] <= r[..., :-1, :]) and torch.all(r[..., :, 1:] <= r[..., :, :-1])
    assert torch.all(r <= g)
    assert torch.equal(running_min(r), r)                                         # idempotent
    mono = torch.linspace(2, 0, 32).view(8, 4).expand(2, 3, 8, 4).contiguous()   # already monotone
    mono = running_min(mono)
    assert torch.equal(running_min(mono), mono)
    # tail-sum ablation is monotone by construction
    p = LossPredictor(hidden=16, n_tasks=3, n_k=8, n_l=4, width=8, formula="tailsum")
    out = p(torch.randn(5, 16), torch.randn(5))
    assert torch.all(out[..., 1:, :] <= out[..., :-1, :] + 1e-6) and torch.all(out[..., 1:] <= out[..., :-1] + 1e-6)


def _brute(grid, w, n_max, lam, levels):
    """Reference minimum with itertools (tiny grids only)."""
    B, T, n_k, n_l = grid.shape
    cost = grid_costs(levels, n_k).reshape(-1)
    best = []
    for b in range(B):
        L = grid[b].reshape(T, -1)
        vals = []
        for combo in itertools.product(range(len(cost)), repeat=T):
            c = sum(cost[p] for p in combo)
            if c <= n_max:
                vals.append((sum(w[b, t] * L[t, p] for t, p in enumerate(combo)) + lam * c).item())
        best.append(min(vals))
    return torch.tensor(best)


def test_greedy_vs_bruteforce_tiny():
    torch.manual_seed(0)
    levels = [0, 1]                                    # l in {1, 2}
    for trial in range(4):
        raw = torch.rand(3, 3, 4, 2)
        grid = running_min(raw.flip(-2).cumsum(-2).flip(-2) + raw)               # decreasing in k
        w = torch.distributions.Dirichlet(torch.ones(3)).sample((3,))
        for n_max, lam in ((6, 0.0), (10, 0.01), (24, 0.05)):
            ke, le = exact(grid, w, n_max, lam, levels)
            kg, lg, _ = greedy(grid, w, n_max, lam, levels)
            oe = objective_of(grid, ke, le, w, lam, levels)
            og = objective_of(grid, kg, lg, w, lam, levels)
            assert torch.allclose(oe, _brute(grid, w, n_max, lam, levels), atol=1e-5)  # exact is exact
            assert torch.all(og >= oe - 1e-6)                                         # greedy never beats it
            assert torch.all((ke * le).sum(-1) <= n_max) and torch.all((kg * lg).sum(-1) <= n_max)
    # on convex separable curves with one length, greedy IS optimal (Fox 1966)
    k = torch.arange(1, 9, dtype=torch.float32)
    curves = torch.stack([1 / k, 2 / k ** 1.5, 0.5 / k ** 0.7])                   # convex, decreasing
    grid = curves.view(1, 3, 8, 1)
    w = torch.tensor([[0.2, 0.5, 0.3]])
    for n_max in (12, 20, 32, 64):
        kg, lg, _ = greedy(grid, w, n_max, 0.0, [2])
        ke, le = exact(grid, w, n_max, 0.0, [2])
        assert torch.allclose(objective_of(grid, kg, lg, w, 0.0, [2]), objective_of(grid, ke, le, w, 0.0, [2]))
    # skip rule: the steepest step does not fit, a smaller one that fits is taken
    g = torch.full((1, 3, 2, 2), 1.0)
    g[0, 0, :, :] = torch.tensor([[1.0, 0.95], [0.9, 0.0]])                       # (2 tokens, 2 sym) = 4 symbols: steep
    g[0, 1, :, :] = torch.tensor([[1.0, 0.8], [0.8, 0.8]])                         # 1 extra symbol helps
    kg, lg, _ = greedy(g, torch.full((1, 3), 1 / 3), 5, 0.0, [0, 1])
    assert ((kg * lg).sum() <= 5) and (kg * lg)[0, 1] == 2                         # took the fitting step


# ── smoke: one forward + backward of every new trainable part ────────────────

def test_smoke_varlen():
    old, new, tok = _pair(J=8)
    new.train()
    ids, am, y = _batch(tok)
    snr = torch.tensor([-5.0, 0.0, 5.0, 10.0])
    out = nested_forward(new, {"input_ids": ids, "attention_mask": am}, "Rayleigh", snr)
    loss = sum(F.cross_entropy(l, y[:, t]) for t, l in enumerate(out["logits"]))
    loss.backward()
    assert new.ch_encoder.nets[0][2].weight.grad.abs().sum() > 0
    print(f"\n[varlen stage 1] task tokens {tuple(new.encode(ids, am)[1].shape)} -> symbols per token "
          f"{out['l'].tolist()} x tokens {out['k'].tolist()} -> symbols {out['symbols'].tolist()} "
          f"-> logits {[tuple(l.shape) for l in out['logits']]}, loss {loss.item():.3f}")

    new.eval()
    for p in new.parameters():
        p.requires_grad = False
    with torch.no_grad():
        cls, t = new.encode(ids, am)
    alloc = ExtendedAllocator(hidden=cls.shape[-1], n_tasks=3, max_tokens=8, use_channel=False)
    with torch.no_grad():
        alloc.len_head.weight.normal_(0, 0.1)
        alloc.count_head.weight.normal_(0, 0.1)
    w = torch.tensor([[0.2, 0.3, 0.5]] * 4)
    o = forward(new, alloc, "ext", cls, t, "Rayleigh", snr, w, 64)
    cw = {"sentiment": None, "fls": None, "esg": None}
    loss = objective(o, y, w, cw, 0.00125, 64, 0.01)
    loss.backward()
    assert alloc.len_head.weight.grad.abs().sum() > 0 and alloc.count_head.weight.grad.abs().sum() > 0
    assert torch.all(o["symbols"] <= 64)
    print(f"[method A] CLS {tuple(cls.shape)} -> k {o['k_hard'].tolist()}, l {o['l_hard'].tolist()} "
          f"-> symbols {o['symbols'].tolist()} (soft {[round(v, 1) for v in o['soft_symbols'].tolist()]}), "
          f"loss {loss.item():.3f}")

    pred = LossPredictor(hidden=cls.shape[-1], n_tasks=3, n_k=8, n_l=4, width=32)
    real = new.realization(4, "Rayleigh")
    target, _ = loss_grid(new, t, y, snr, real, cw)
    p = pred(cls, snr)
    loss = F.mse_loss(p, target)
    loss.backward()
    assert pred.net[0].weight.grad.abs().sum() > 0
    k, l, steps = greedy(running_min(p.detach()), w, 64, 0.00125, [0, 1, 2, 3])
    ke, le = exact(running_min(p.detach()), w, 64, 0.00125, [0, 1, 2, 3])
    print(f"[method B] predicted grid {tuple(p.shape)} (target {tuple(target.shape)}), mse {loss.item():.3f} "
          f"-> greedy k {k.tolist()} l {l.tolist()} ({steps.tolist()} steps), exact k {ke.tolist()} l {le.tolist()}")


if __name__ == "__main__":
    import inspect
    import sys
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and inspect.isfunction(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:                                   # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {e!r}")
    sys.exit(1 if failed else 0)
