"""
tokenalloc/varlen_alloc.py
──────────────────────────
Stage 2 on the frozen variable-length pipeline (tokenalloc/varlen.py): the allocator
alone is trained, every other weight stays frozen. Two allocators:

  mode "ext"  METHOD A, extended ICC allocator. Each task chooses its token count k_t
              AND its symbols per token l_t in {1, 2, 4, 8}:
                count score   s_t     = b_t(u)  + softplus(g_t(u))  * w_t
                length score  s_len_t = b'_t(u) + softplus(g'_t(u)) * w_t
                c_t = 1 + 7 sigmoid(s_t)            (soft tokens,  k_t = round(c_t))
                m_t = 3 sigmoid(s_len_t)            (soft level,   l_t = 2^round(m_t))
              cost  lambda * sum_t c_t * 2^{m_t}   (soft symbols)
              + a small hinge on the soft total above N_max,
              cap repair on the hard values (never exceeds N_max).
  mode "icc"  the ICC allocator (k only, l = 4) retrained on the new pipeline: the paper's
              Allocator with cap N_max / 4 tokens, per-task max 8, cost lambda * 4 sum_t c_t.

lambda is a price per SYMBOL here (the paper's 0.005 per token = 0.00125 per symbol).
Both start at an equal split with l = 4 (zero output layers, gain biases -5).
"""

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.channel import CHANNELS, eval_generator
from common.data import TASKS
from common.utils import sample_train_snr
from tokenalloc.allocator import Allocator, hard_counts, soft_counts, straight_through
from tokenalloc.model import SYMBOLS_PER_TOKEN
from tokenalloc.train import UNIFORM, cache_features, sample_priority, task_loss
from tokenalloc.varlen import LEVELS, L_MAX, N_LEVELS

MAX_LEVEL = N_LEVELS - 1                      # 3 -> l = 8


class ExtendedAllocator(Allocator):
    """The ICC allocator plus a length head (and its own priority gain) per task."""

    def __init__(self, hidden=768, n_tasks=3, max_tokens=8, **kw):
        kw.setdefault("priority_mode", "gain")
        if kw["priority_mode"] != "gain":
            raise ValueError("the extended allocator uses the gain form only")
        super().__init__(hidden=hidden, n_tasks=n_tasks, max_tokens=max_tokens, **kw)
        width = self.count_head.in_features
        self.len_head = nn.Linear(width, n_tasks)
        self.len_gain_head = nn.Linear(width, n_tasks)
        nn.init.zeros_(self.len_head.weight)
        # 3 sigmoid(b) = 2  ->  b = log 2: soft level 2, l = 4 at the start
        nn.init.constant_(self.len_head.bias, math.log(2.0))
        nn.init.zeros_(self.len_gain_head.weight)
        nn.init.constant_(self.len_gain_head.bias, -5.0)

    def forward(self, cls, snr_db, channel_onehot, w, confidence=None):
        B = cls.shape[0]
        if not self.use_priority:
            w = torch.full_like(w, 1.0 / w.shape[-1])
        parts = [
            cls if self.use_sentence else torch.zeros_like(cls),
            self.snr_emb((snr_db / 10.0).view(B, 1)) if self.use_snr
            else torch.zeros(B, self.snr_emb[0].out_features, device=cls.device),
            self.ch_emb(channel_onehot) if self.use_channel
            else torch.zeros(B, self.ch_emb[0].out_features, device=cls.device),
        ]
        if self.use_confidence:
            parts.append(confidence.detach())
        h = self.trunk(torch.cat(parts, dim=-1))
        count = self.count_head(h) + F.softplus(self.gain_head(h)) * w
        length = self.len_head(h) + F.softplus(self.len_gain_head(h)) * w
        return count, length


# ── decode (fixed math, no weights) ──────────────────────────────────────────

def soft_tokens(count_scores, max_tokens=8):
    """c_t = 1 + (max-1) sigmoid(s_t): no shrink, the cap is counted in symbols."""
    return 1.0 + (max_tokens - 1) * torch.sigmoid(count_scores)


def soft_level(len_scores):
    """m_t = 3 sigmoid(s_len_t) in (0, 3)."""
    return MAX_LEVEL * torch.sigmoid(len_scores)


def hard_lengths(m_soft):
    """l_t = 2^round(m_t) in {1, 2, 4, 8}."""
    return torch.pow(2.0, torch.round(m_soft.detach()).clamp(0, MAX_LEVEL))


def cap_repair(k, l, n_max, w):
    """
    While sum_t k_t l_t > N_max: take the task using the most symbols (ties: lowest
    priority), remove one token if k_t > 1, else halve l_t. Returns (k, l, repaired)
    with repaired [B] = True where at least one step was taken. Always ends within
    N_max when N_max >= T (one token of one symbol per task).
    """
    k, l = k.clone(), l.clone()
    B, T = k.shape
    if n_max < T:
        raise ValueError(f"N_max={n_max} is below one symbol per task")
    repaired = torch.zeros(B, dtype=torch.bool, device=k.device)
    ar = torch.arange(B, device=k.device)
    tie = -1e-3 * w                                     # lower priority wins ties (scores < 1 apart)
    while True:
        over = (k * l).sum(-1) > n_max
        if not over.any():
            break
        repaired |= over
        use = (k * l) + tie
        t = use.argmax(-1)
        kt, lt = k[ar, t], l[ar, t]
        dec_k = over & (kt > 1)
        dec_l = over & (kt <= 1) & (lt > 1)
        k[ar[dec_k], t[dec_k]] -= 1
        l[ar[dec_l], t[dec_l]] /= 2
    return k, l, repaired


def decode_ext(count_scores, len_scores, n_max, w, max_tokens=8):
    c = soft_tokens(count_scores, max_tokens)
    m = soft_level(len_scores)
    k0 = torch.round(c.detach()).clamp(1, max_tokens)
    l0 = hard_lengths(m)
    k, l, repaired = cap_repair(k0, l0, n_max, w)
    return {"c_soft": c, "m_soft": m, "len_soft": torch.pow(2.0, m), "k_hard": k, "l_hard": l,
            "repaired": repaired, "soft_symbols": (c * torch.pow(2.0, m)).sum(-1)}


# ── one forward pass of either allocator on cached features ─────────────────

def channel_onehot(channel, B, device):
    return F.one_hot(torch.full((B,), CHANNELS.index(channel), device=device), len(CHANNELS)).float()


def allocate(model, alloc, mode, cls, snr, channel, w, n_max):
    """Returns the decision dict; k_hard / l_hard are [B, T] floats."""
    B = cls.shape[0]
    oh = channel_onehot(channel, B, cls.device)
    if mode == "ext":
        cs, ls = alloc(cls, snr, oh, w)
        return decode_ext(cs, ls, n_max, w, alloc.max_tokens)
    if mode == "icc":
        cap = n_max // SYMBOLS_PER_TOKEN
        scores, _ = alloc(cls, snr, oh, w)
        c = soft_counts(scores, cap, alloc.max_tokens)
        k = hard_counts(c, cap, w, alloc.max_tokens)
        l = torch.full_like(k, float(SYMBOLS_PER_TOKEN))
        return {"c_soft": c, "len_soft": None, "k_hard": k, "l_hard": l,
                "repaired": torch.zeros(B, dtype=torch.bool, device=cls.device),
                "soft_symbols": SYMBOLS_PER_TOKEN * c.sum(-1)}
    raise ValueError(mode)


def forward(model, alloc, mode, cls, task_out, channel, snr, w, n_max, generator=None):
    real = model.realization(cls.shape[0], channel, generator, device=cls.device)
    a = allocate(model, alloc, mode, cls, snr, channel, w, n_max)
    out = model.transmit_decode_varlen(task_out, snr, real, a["k_hard"], a["l_hard"],
                                       c_soft=a["c_soft"], len_soft=a["len_soft"])
    out.update(a)
    return out


def objective(out, labels, w, class_w, lam, n_max, hinge):
    """sum_t w_t CE_t + lambda * soft symbols + hinge * relu(soft symbols - N_max)."""
    loss, _ = task_loss(out["logits"], labels, w, class_w)
    soft = out["soft_symbols"]
    return loss + lam * soft.mean() + hinge * F.relu(soft - n_max).mean()


def build_allocator(model, mode, alloc_cfg, max_tokens):
    H = model.encoder.hidden
    kw = dict(use_sentence=alloc_cfg.get("use_sentence", True), use_snr=alloc_cfg.get("use_snr", True),
              use_channel=alloc_cfg.get("use_channel", False), use_priority=alloc_cfg.get("use_priority", True))
    if mode == "ext":
        return ExtendedAllocator(hidden=H, n_tasks=model.T, max_tokens=max_tokens, **kw)
    return Allocator(hidden=H, n_tasks=model.T, max_tokens=max_tokens, priority_mode="gain", **kw)


# ── training ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(model, alloc, mode, feats, cfg, n_max, batch_size):
    """Same objective as paper stage 2: unweighted task loss at equal priority + lambda * hard symbols."""
    cls, task_out, labels = feats
    lam = float(cfg["varlen"]["lambda"])
    lo, hi = cfg["train"].get("snr_range", [-10, 10])
    channels = cfg["train"]["channels"]
    draws = int(cfg["train"].get("val_draws", 1))
    tot = 0.0
    for bi, s in enumerate(range(0, cls.shape[0], batch_size)):
        c, t, y = cls[s:s + batch_size], task_out[s:s + batch_size], labels[s:s + batch_size]
        B = c.shape[0]
        for ch in channels:
            for r in range(draws):
                g = eval_generator(cfg["noise_seed"] + 7 + 1000 * r, ch, 0.0, bi)
                snr = (torch.rand(B, generator=g) * (hi - lo) + lo).to(c.device)
                w = torch.tensor(UNIFORM, device=c.device).expand(B, 3)
                out = forward(model, alloc, mode, c, t, ch, snr, w, n_max, generator=g)
                loss = task_loss(out["logits"], y, w, {n: None for n in TASKS})[0].item()
                tot += (loss + lam * out["symbols"].float().mean().item()) * B
    return tot / (cls.shape[0] * len(channels) * draws)


def train_stage2(model, alloc, mode, loaders, class_w, cfg, seed, device, log, feats=None):
    """Only `alloc` is trained; the variable-length pipeline is frozen and its features cached."""
    tr, vl = cfg["train"], cfg["varlen"]
    n_max, lam, hinge = int(vl["n_max"]), float(vl["lambda"]), float(vl.get("hinge", 0.01))
    bs = tr.get("batch_size", 16)
    rng, pyrng = np.random.default_rng(seed), random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        p.requires_grad = False
    for p in alloc.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(alloc.parameters(), lr=tr.get("lr_allocator", 1e-3), weight_decay=0.01)
    if feats is None:
        feats = {s: cache_features(model, loaders[s], device) for s in ("train", "val")}
    train_feats, val_feats = feats["train"], feats["val"]
    model.eval()
    tag = f"[{mode}"
    best = validate(model, alloc, mode, val_feats, cfg, n_max, bs)
    best_state = {k: v.detach().cpu().clone() for k, v in alloc.state_dict().items()}
    log(f"  {tag} 0] val={best:.4f} (equal-split start, l=4)")
    history = []
    N = train_feats[0].shape[0]
    for ep in range(1, tr.get("epochs_allocator", 80) + 1):
        perm = torch.randperm(N, generator=gen).to(device)
        tot, steps, syms, rep = 0.0, 0, 0.0, 0.0
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            c, t, y = train_feats[0][idx], train_feats[1][idx], train_feats[2][idx]
            B = c.shape[0]
            channel = pyrng.choice(tr["channels"])
            snr = sample_train_snr(B, tr.get("snr_range", [-10, 10]), device)
            w = torch.tensor(sample_priority(tr.get("priority", {}), rng), device=device, dtype=torch.float32)
            out = forward(model, alloc, mode, c, t, channel, snr, w.expand(B, 3), n_max)
            loss = objective(out, y, w, class_w, lam, n_max, hinge)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(alloc.parameters(), 1.0)
            opt.step()
            tot, steps = tot + loss.item(), steps + 1
            syms += out["symbols"].float().mean().item()
            rep += out["repaired"].float().mean().item()
        val = validate(model, alloc, mode, val_feats, cfg, n_max, bs)
        rec = {"phase": f"stage2_{mode}", "epoch": ep, "train_loss": tot / steps, "avg_symbols": syms / steps,
               "repair_rate": rep / steps, "val_loss": val}
        history.append(rec)
        log(f"  {tag} {ep}] train={rec['train_loss']:.4f} symbols={rec['avg_symbols']:.1f} "
            f"repaired={100 * rec['repair_rate']:.1f}% val={val:.4f}")
        if val < best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in alloc.state_dict().items()}
    alloc.load_state_dict(best_state)
    return history
