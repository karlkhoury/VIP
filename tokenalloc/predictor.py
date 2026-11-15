"""
tokenalloc/predictor.py
───────────────────────
METHOD B: loss predictor + greedy, on a frozen pipeline (no joint training).

A small network reads the sentence summary (CLS) and the SNR and predicts, for every
task t and every setting (k tokens, l symbols per token), the loss CE_t(k, l). The
priority is NOT an input: it only enters the decision. The decision then solves

    minimize  sum_t w_t L_t(k_t, l_t) + lambda * sum_t k_t l_t
    s.t.      1 <= k_t <= 8,  l_t in {1, 2, 4, 8},  sum_t k_t l_t <= N_max

either greedily or exactly (brute force over the 32^3 combinations).

Fixes against the first draft (docs/journal_allocator/next_steps.tex):
  Fix 1  the predictor outputs the 32 losses per task freely (squared error); a running
         minimum over the grid (cummin over k, then over l) is taken at decision time.
         The double tail-sum of softplus terms is kept only as an ablation ("tailsum").
  Fix 2  greedy: when the steepest next point does not fit the remaining budget it is
         skipped and the steepest point that fits is taken. The exact solution is
         computed too, to measure the greedy-vs-exact gap and the unused budget.
  Fix 5  SNR-only ablation: the same predictor without the CLS input.
The same class-weighted CE as Method A is the regression target.

Grids are [B, T, n_k, n_l]: entry (k-1, i) is the loss with k tokens of LEVELS[levels[i]]
symbols. Flattened, point p = (k-1) * n_l + i, with cost[p] = k * LEVELS[levels[i]].
Phase 0 uses levels = [2] (l = 4 only, 8 settings per task, 24 outputs).
"""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.channel import eval_generator
from tokenalloc.varlen import LEVELS, grid_costs, loss_grid


class LossPredictor(nn.Module):
    def __init__(self, hidden=768, n_tasks=3, n_k=8, n_l=4, width=128, emb=32,
                 use_sentence=True, formula="free"):
        super().__init__()
        if formula not in ("free", "tailsum"):
            raise ValueError(formula)
        self.T, self.n_k, self.n_l = n_tasks, n_k, n_l
        self.use_sentence, self.formula = use_sentence, formula
        self.snr_emb = nn.Sequential(nn.Linear(1, emb), nn.ReLU())
        self.net = nn.Sequential(nn.Linear(hidden + emb, width), nn.ReLU(),
                                 nn.Linear(width, n_tasks * n_k * n_l))

    def init_bias(self, mean_grid):
        """Start (approximately) at the mean training grid [T, n_k, n_l], in either form."""
        with torch.no_grad():
            self.net[2].weight.mul_(0.1)
            if self.formula == "free":
                self.net[2].bias.copy_(mean_grid.reshape(-1))
                return
            # tail-sum form: invert L(k, m) = sum_{i>=k, j>=m} softplus(delta) on the (monotone) mean grid;
            # the mixed second difference of a monotone grid can be negative, so it is clamped at 1e-3
            M = running_min(mean_grid.unsqueeze(0))[0]
            Mp = F.pad(M, (0, 1, 0, 1))                                          # zeros beyond the edges
            d = Mp[:, :-1, :-1] - Mp[:, 1:, :-1] - Mp[:, :-1, 1:] + Mp[:, 1:, 1:]
            self.net[2].bias.copy_(torch.log(torch.expm1(d.clamp_min(1e-3))).reshape(-1))

    def forward(self, cls, snr_db):
        B = cls.shape[0]
        c = cls if self.use_sentence else torch.zeros_like(cls)
        u = torch.cat([c, self.snr_emb((snr_db / 10.0).view(B, 1))], dim=-1)
        out = self.net(u).view(B, self.T, self.n_k, self.n_l)
        if self.formula == "free":
            return out
        # ablation: L(k, m) = sum_{i>=k} sum_{j>=m} softplus(delta_{i,j}), monotone by construction
        sp = F.softplus(out)
        return sp.flip(-1).cumsum(-1).flip(-1).flip(-2).cumsum(-2).flip(-2)


def running_min(grid):
    """Non-increasing in k (dim -2) and then in l (dim -1): sending more never predicts more loss."""
    return grid.cummin(dim=-2).values.cummin(dim=-1).values


# ── decisions on a loss grid ──────────────────────────────────────────────────

def flat(grid):
    B, T, n_k, n_l = grid.shape
    return grid.reshape(B, T, n_k * n_l)


def point_to_kl(p, n_l, levels):
    """p [B, T] -> k, l [B, T] floats."""
    lv = torch.tensor([LEVELS[i] for i in levels], device=p.device, dtype=torch.float32)
    return (p // n_l + 1).float(), lv[p % n_l]


def greedy(grid, w, n_max, lam, levels):
    """
    grid [B, T, n_k, n_l] (already running-min'd), w [B, T]. Start every task at its
    cheapest point. Repeat: among all (task, more expensive point with lower loss that
    FITS the remaining budget), take the steepest, i.e. the largest w_t * dLoss / dSymbols;
    ties go to the cheaper step. Stop when the steepest rate is not above lambda or
    nothing fits. Returns k, l [B, T] and the number of steps taken.
    """
    B, T, n_k, n_l = grid.shape
    L = flat(grid)
    cost = grid_costs(levels, n_k, grid.device).reshape(-1)                      # [P]
    P = cost.numel()
    p = torch.full((B, T), int(cost.argmin()), dtype=torch.long, device=grid.device)
    if T * cost.min() > n_max:
        raise ValueError("N_max is below the cheapest setting of every task")
    active = torch.ones(B, dtype=torch.bool, device=grid.device)
    ar = torch.arange(B, device=grid.device)
    steps = torch.zeros(B, dtype=torch.long, device=grid.device)
    for _ in range(T * P):
        Lc = L.gather(2, p.unsqueeze(-1))                                         # [B, T, 1]
        cc = cost[p].unsqueeze(-1)                                                # [B, T, 1]
        rem = (n_max - cost[p].sum(-1)).view(B, 1, 1)
        dL, dc = Lc - L, cost.view(1, 1, P) - cc
        ok = (dc > 0) & (dL > 0) & (dc <= rem)
        rate = (w.unsqueeze(-1) * dL / dc.clamp_min(1e-9)) - 1e-9 * dc            # ties -> cheaper
        rate = rate.masked_fill(~ok, float("-inf")).view(B, T * P)
        best, idx = rate.max(-1)
        active &= best > lam
        if not active.any():
            break
        t, q = idx // P, idx % P
        p[ar[active], t[active]] = q[active]
        steps += active.long()
    k, l = point_to_kl(p, n_l, levels)
    return k, l, steps


def exact(grid, w, n_max, lam, levels, chunk=64):
    """Brute force over every combination of points (T = 3): the true minimum."""
    B, T, n_k, n_l = grid.shape
    assert T == 3, "brute force is written for three tasks"
    L = flat(grid)
    cost = grid_costs(levels, n_k, grid.device).reshape(-1)
    P = cost.numel()
    csum = cost.view(P, 1, 1) + cost.view(1, P, 1) + cost.view(1, 1, P)          # [P, P, P]
    pen = torch.where(csum <= n_max, lam * csum, torch.full_like(csum, float("inf")))
    best = []
    for s in range(0, B, chunk):
        o = w[s:s + chunk].unsqueeze(-1) * L[s:s + chunk]                         # [b, T, P]
        tot = o[:, 0, :, None, None] + o[:, 1, None, :, None] + o[:, 2, None, None, :] + pen
        best.append(tot.view(tot.shape[0], -1).argmin(-1))
    i = torch.cat(best)
    p = torch.stack([i // (P * P), (i // P) % P, i % P], dim=-1)
    return point_to_kl(p, n_l, levels)


def objective_of(grid, k, l, w, lam, levels):
    """Measured (or predicted) objective sum_t w_t L_t(k_t, l_t) + lam * sum k l, per sentence."""
    n_l = grid.shape[-1]
    lv = torch.tensor([LEVELS[i] for i in levels], device=grid.device)
    li = (l.unsqueeze(-1) == lv).float().argmax(-1)
    p = (k.long() - 1) * n_l + li
    Lp = flat(grid).gather(2, p.unsqueeze(-1)).squeeze(-1)
    return (w * Lp).sum(-1) + lam * (k * l).sum(-1)


# ── training ──────────────────────────────────────────────────────────────────

def grid_of(model, task_out, labels, snr, real, class_w, levels, n_k=8):
    ce, _ = loss_grid(model, task_out, labels, snr, real, class_w, levels, n_k)
    return ce


class TargetSource:
    """
    Measured loss grids of a set of sentences on a frozen pipeline. `parts` is a list of
    (model, task_out, labels, row_index) so cross-fitting can take each sentence's losses
    from the pipeline that did NOT train on it; the predictor input (CLS) always comes
    from the deployed pipeline.
    """

    def __init__(self, cls_in, parts, class_w, levels, channel, n_k=8):
        self.cls = cls_in
        self.parts = parts
        self.class_w, self.levels, self.channel, self.n_k = class_w, levels, channel, n_k
        N = cls_in.shape[0]
        self.owner = torch.empty(N, dtype=torch.long)
        self.local = torch.empty(N, dtype=torch.long)
        for j, (_, _, _, rows) in enumerate(parts):
            self.owner[rows] = j
            self.local[rows] = torch.arange(len(rows))

    def __len__(self):
        return self.cls.shape[0]

    def targets(self, idx, snr, generator=None):
        idx = idx.cpu()
        device = self.cls.device
        out = torch.empty(len(idx), len(TASKS_), self.n_k, len(self.levels), device=device)
        for j, (model, task_out, labels, _) in enumerate(self.parts):
            sel = (self.owner[idx] == j).nonzero().flatten()
            if len(sel) == 0:
                continue
            li = self.local[idx[sel]].to(device)
            real = model.realization(len(sel), self.channel, generator, device=device)
            out[sel.to(device)] = grid_of(model, task_out[li], labels[li], snr[sel.to(device)], real,
                                          self.class_w, self.levels, self.n_k)
        return out


TASKS_ = ("sentiment", "fls", "esg")


@torch.no_grad()
def fixed_targets(source, cfg, batch_size, draws=1, seed_offset=11):
    """Validation set with fixed SNR and noise draws: (cls, snr, grid) tensors."""
    lo, hi = cfg["train"].get("snr_range", [-10, 10])
    C, S, G = [], [], []
    N = len(source)
    for r in range(draws):
        for bi, s in enumerate(range(0, N, batch_size)):
            idx = torch.arange(s, min(s + batch_size, N))
            g = eval_generator(cfg["noise_seed"] + seed_offset + 1000 * r, source.channel, 0.0, bi)
            snr = (torch.rand(len(idx), generator=g) * (hi - lo) + lo).to(source.cls.device)
            C.append(source.cls[idx.to(source.cls.device)])
            S.append(snr)
            G.append(source.targets(idx, snr, generator=g))
    return torch.cat(C), torch.cat(S), torch.cat(G)


def train_predictor(pred, train_src, val_set, cfg, seed, device, log, name="pred"):
    """
    Squared error between predicted and measured grids. Every epoch each training
    sentence gets a fresh SNR ~ U[-10, 10] dB and a fresh channel draw, so the target is
    a noisy sample of the expected loss; the network learns its conditional mean.
    The epoch with the lowest validation MSE is kept (validation regret is logged).
    """
    pc = cfg["predictor"]
    epochs, bs = int(pc.get("epochs", 30)), int(pc.get("batch_size", 64))
    lam, n_max = float(cfg["varlen"]["lambda"]), int(cfg["varlen"]["n_max"])
    levels = list(pc["levels"])
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(pred.parameters(), lr=float(pc.get("lr", 1e-3)), weight_decay=0.01)
    vc, vs, vg = val_set
    with torch.no_grad():                         # start the free form at the mean training grid
        idx = torch.randperm(len(train_src), generator=gen)[:min(len(train_src), 512)]
        lo, hi = cfg["train"].get("snr_range", [-10, 10])
        snr = (torch.rand(len(idx), generator=gen) * (hi - lo) + lo).to(device)
        pred.init_bias(train_src.targets(idx, snr, generator=gen).mean(0))

    def val_metrics():
        pred.eval()
        with torch.no_grad():
            p = pred(vc, vs)
            mse = F.mse_loss(p, vg).item()
            w = torch.full((vc.shape[0], 3), 1 / 3, device=device)
            kp, lp, _ = greedy(running_min(p), w, n_max, lam, levels)
            ko, lo_, _ = greedy(running_min(vg), w, n_max, lam, levels)
            regret = (objective_of(vg, kp, lp, w, lam, levels) - objective_of(vg, ko, lo_, w, lam, levels)).mean().item()
        pred.train()
        return mse, regret

    best_mse, regret = val_metrics()
    best_state = {k: v.detach().cpu().clone() for k, v in pred.state_dict().items()}
    log(f"  [pred {name} 0] val_mse={best_mse:.4f} regret={regret:.4f}")
    history = []
    N = len(train_src)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N, generator=gen)
        tot, steps = 0.0, 0
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            snr = (torch.rand(len(idx), generator=gen) * (hi - lo) + lo).to(device)
            with torch.no_grad():
                target = train_src.targets(idx, snr, generator=gen)
            loss = F.mse_loss(pred(train_src.cls[idx.to(device)], snr), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, steps = tot + loss.item(), steps + 1
        mse, regret = val_metrics()
        history.append({"phase": f"predictor_{name}", "epoch": ep, "train_mse": tot / steps,
                        "val_mse": mse, "val_regret": regret})
        log(f"  [pred {name} {ep}] train_mse={tot / steps:.4f} val_mse={mse:.4f} regret={regret:.4f}")
        if mse < best_mse:
            best_mse = mse
            best_state = {k: v.detach().cpu().clone() for k, v in pred.state_dict().items()}
    pred.load_state_dict(best_state)
    pred.eval()
    return history


# ── Phase 0 diagnostic: where does the loss vary? ────────────────────────────

@torch.no_grad()
def variance_split(model, feats, class_w, levels, channel, snrs, noise_seed, draws=4, batch_size=64):
    """
    Measured losses L[s, snr, r, t, k, l] of `feats` sentences at fixed SNRs, `draws`
    channel draws each. Splits the variance of L (per task and setting, then averaged)
    into: SNR (between SNR means), sentence (between sentences at a given SNR, corrected
    for the draw noise), channel draw (within sentence and SNR). A predictor from CLS and
    SNR can at best explain the first two.
    """
    cls, task_out, labels = feats
    N = cls.shape[0]
    allg = []
    for si, s in enumerate(snrs):
        per_s = []
        for r in range(draws):
            parts = []
            for bi, b in enumerate(range(0, N, batch_size)):
                sl = slice(b, b + batch_size)
                B = labels[sl].shape[0]
                g = eval_generator(noise_seed + 23 + 1000 * r, channel, float(s), bi)
                real = model.realization(B, channel, g, device=cls.device)
                snr = torch.full((B,), float(s), device=cls.device)
                parts.append(grid_of(model, task_out[sl], labels[sl], snr, real, class_w, levels))
            per_s.append(torch.cat(parts))
        allg.append(torch.stack(per_s, 1))                                       # [N, R, T, k, l]
    L = torch.stack(allg, 1).double()                                            # [N, S, R, T, k, l]
    total = L.var(dim=(0, 1, 2), unbiased=False)
    m_sr = L.mean(2)                                                             # [N, S, ...]
    noise = L.var(2, unbiased=True).mean((0, 1))                                 # within draws
    snr_part = m_sr.mean(0).var(0, unbiased=False)                               # between SNR means
    sent_part = (m_sr.var(0, unbiased=False).mean(0) - noise / draws).clamp_min(0)
    tot = total.mean().item()
    return {"total_var": tot,
            "snr_share": snr_part.mean().item() / tot,
            "sentence_share": sent_part.mean().item() / tot,
            "draw_share": noise.mean().item() / tot,
            "per_task": {t: {"snr": snr_part[i].mean().item() / max(total[i].mean().item(), 1e-12),
                             "sentence": sent_part[i].mean().item() / max(total[i].mean().item(), 1e-12),
                             "draw": noise[i].mean().item() / max(total[i].mean().item(), 1e-12)}
                         for i, t in enumerate(TASKS_)}}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
