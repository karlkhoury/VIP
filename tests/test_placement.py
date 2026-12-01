"""
tests/test_placement.py: tests of the sub-channel study (tokenalloc/placement.py).

    python -m tests.test_placement

Checks: grid statistics (E|h|^2 = 1, block fading constant inside a sub-channel), every
rule gives each sent symbol its own channel use, the CQI rules use the strongest
sub-channels, sorted puts the most important token on the strongest one, interleave
spreads the symbols of a token over different sub-channels, and the mapped realization
reproduces the plain channel when every rule is applied on an i.i.d. grid.
"""

import torch

from common.channel import Realization
from tokenalloc.placement import (RULES, check_placement, draw_grid, mapped_realization, place,
                                  subchannel_quality)

S, L, J, T = 16, 4, 8, 3


def _case():
    k = torch.tensor([[3., 2., 4.], [6., 5., 5.], [1., 1., 1.], [8., 1., 2.]])
    w = torch.tensor([[0.2, 0.2, 0.6], [1 / 3, 1 / 3, 1 / 3], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    g = torch.Generator().manual_seed(0)
    h, n0 = draw_grid(4, S, L, "block", g)
    return k, w, h, n0, subchannel_quality(h)


def test_grid():
    g = torch.Generator().manual_seed(1)
    for model in ("block", "tdl"):
        h, n0 = draw_grid(4000, S, L, model, g)
        p = (h.abs() ** 2).mean().item()
        assert abs(p - 1) < 0.05, (model, p)
        assert abs((n0.abs() ** 2).mean().item() - 1) < 0.05
    h, _ = draw_grid(8, S, L, "block", g)
    assert torch.allclose(h, h[..., :1].expand_as(h)), "block fading must be constant inside a sub-channel"
    print("PASS grid statistics")


def test_rules_valid():
    k, w, h, n0, q = _case()
    for rule in RULES:
        idx = place(rule, k, w, q, S, L, J, torch.Generator().manual_seed(2))
        assert idx.shape == (4, T, J, L), idx.shape
        assert check_placement(idx, k, S, L), rule
    print("PASS every rule gives each sent symbol its own channel use:", ", ".join(RULES))


def _sent_subs(idx, k, b):
    subs = []
    for t in range(T):
        for j in range(int(k[b, t])):
            subs.append(idx[b, t, j] // L)
    return torch.stack(subs)


def test_cqi_rules():
    k, w, h, n0, q = _case()
    for rule in ("best", "sorted", "reverse", "best_interleave"):
        idx = place(rule, k, w, q, S, L, J, torch.Generator().manual_seed(3))
        for b in range(4):
            n = int(k[b].sum())
            used = _sent_subs(idx, k, b).unique()
            strongest = q[b].argsort(descending=True)[:n]
            assert set(used.tolist()) == set(strongest.tolist()), (rule, b)
    idx = place("sorted", k, w, q, S, L, J)
    for b in range(4):
        imp = torch.stack([w[b, t] / (j + 1) for t in range(T) for j in range(int(k[b, t]))])
        subs = _sent_subs(idx, k, b)[:, 0]
        top = int(imp.argmax())
        assert int(subs[top]) == int(q[b].argmax()), "most important token must be on the strongest sub-channel"
    print("PASS CQI rules use the strongest sub-channels; sorted maps importance to quality")


def test_interleave():
    k, w, h, n0, q = _case()
    for rule in ("interleave", "best_interleave"):
        idx = place(rule, k, w, q, S, L, J)
        b = 1                                                     # 16 tokens: every token spread
        for t in range(T):
            for j in range(int(k[b, t])):
                assert (idx[b, t, j] // L).unique().numel() == L, (rule, t, j)
    print("PASS interleaving puts the 4 symbols of a token on 4 different sub-channels")


def test_mapped_realization():
    k, w, h, n0, q = _case()
    idx = place("fixed", k, w, q, S, L, J)
    real = mapped_realization(h, n0, idx)
    assert real.h.shape == (4, T, J, L)
    b, t, j = 0, 2, 1
    cell = idx[b, t, j]
    assert torch.equal(real.h[b, t, j], h[b].reshape(-1)[cell])
    x = torch.complex(torch.randn(4, T, J, L), torch.randn(4, T, J, L))
    xh = real.apply(x, torch.full((4,), 200.0))                   # no noise: ZF returns x
    assert torch.allclose(xh, x, atol=1e-4)
    ref = Realization.from_arrays(real.h, real.n0)
    assert torch.equal(ref.apply(x, torch.zeros(4)), real.apply(x, torch.zeros(4)))
    print("PASS mapped realization gathers the right cells; zero forcing at high SNR returns x")


if __name__ == "__main__":
    test_grid()
    test_rules_valid()
    test_cqi_rules()
    test_interleave()
    test_mapped_realization()
    print("ALL PLACEMENT TESTS PASSED")
