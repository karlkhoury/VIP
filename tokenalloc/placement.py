"""
tokenalloc/placement.py
───────────────────────
Which channel uses carry which task token (journal extension, sub-channel study).

Deviation from CLAUDE.md §4 (approved for the journal extension): the channel is no
longer i.i.d. per symbol. The frame of N = S x L channel uses is divided into S
sub-channels of L symbols (one task token fits one sub-channel), and the transmitter
knows the quality of every sub-channel (sub-band CQI), not only the average SNR. It
never knows the noise.

Two sub-channel models (draw_grid):
  block  one Rayleigh coefficient per sub-channel, constant over its L symbols,
         independent between sub-channels (block fading).
  tdl    frequency-selective: a P-tap channel with an exponential power delay profile,
         seen on S*L subcarriers; adjacent sub-channels are correlated.
Both have E|h|^2 = 1 per channel use, so the average SNR keeps its meaning.

The counts k_t are decided as before (allocator or equal split, from the AVERAGE SNR);
a placement rule then maps the sent tokens onto the channel uses:

  fixed        no CQI: tokens in frame order (task by task) on sub-channels 0, 1, 2, ...
  random       no CQI: a random set and order of sub-channels
  interleave   no CQI: the symbols of every token are spread evenly over the whole band
  best         CQI: the n strongest sub-channels, tokens in random order among them
  sorted       CQI: the n strongest sub-channels, the most important token on the strongest
  reverse      CQI: the n strongest sub-channels, the most important token on the weakest
               of them (sanity check: should be worse than sorted)
  best_interleave  CQI: the n strongest sub-channels, symbols spread over them

Token importance for sorted/reverse: w_t / j for the j-th token of task t (earlier tokens
carry more information because of nested dropout; a higher priority counts more).
"""

import math

import numpy as np
import pandas as pd
import torch

from common.channel import Realization, _cn, eval_generator

GRID_MODELS = ("block", "tdl")
RULES = ("fixed", "random", "interleave", "best", "sorted", "reverse", "best_interleave")
CSI_RULES = ("best", "sorted", "reverse", "best_interleave")


# ── channel grid ─────────────────────────────────────────────────────────────

def draw_grid(batch, n_sub, sym_per_sub, model="block", generator=None, taps=8, decay=None):
    """
    Fading h and unit noise n0 on the S x L grid of channel uses: two complex [B, S, L]
    tensors on CPU (deterministic under a CPU generator).
    """
    B, S, L = batch, n_sub, sym_per_sub
    if model == "block":
        h = _cn((B, S, 1), generator).expand(B, S, L).contiguous()
    elif model == "tdl":
        decay = decay if decay is not None else taps / 3.0
        p = torch.exp(-torch.arange(taps, dtype=torch.float32) / decay)
        p = p / p.sum()                                          # sum of tap powers = 1
        g = _cn((B, taps), generator) * torch.sqrt(p)
        h = torch.fft.fft(g, n=S * L, dim=-1).reshape(B, S, L)   # E|H_f|^2 = 1
    else:
        raise ValueError(f"unknown grid model {model!r}; choose from {GRID_MODELS}")
    n0 = _cn((B, S, L), generator)
    return h, n0


def subchannel_quality(h):
    """Sub-band CQI: mean |h|^2 over the L uses of each sub-channel -> [B, S]."""
    return (h.real ** 2 + h.imag ** 2).mean(-1)


# ── placement ────────────────────────────────────────────────────────────────

def _slot_rank(k, w, J, mode, generator):
    """
    Rank of every token slot (t, j) among the sent tokens of its sentence: 0 = first to
    be placed. Unsent slots get ranks >= n. k, w [B, T] -> rank [B, T, J] (long), n [B].
    """
    B, T = k.shape
    j = torch.arange(1, J + 1, device=k.device, dtype=torch.float32)
    sent = j.view(1, 1, J) <= k.unsqueeze(-1)                                    # [B, T, J]
    if mode == "frame":                      # task by task, token by token
        key = -torch.arange(T * J, device=k.device, dtype=torch.float32).view(1, T, J).expand(B, T, J)
    elif mode == "importance":               # w_t / j, ties by task order then position
        key = w.unsqueeze(-1) / j.view(1, 1, J)
        key = key - 1e-6 * torch.arange(T * J, device=k.device, dtype=torch.float32).view(1, T, J)
    elif mode == "random":
        key = torch.rand((B, T, J), generator=generator).to(k.device)
    else:
        raise ValueError(mode)
    key = torch.where(sent, key, torch.full_like(key, -math.inf))
    order = key.reshape(B, -1).argsort(dim=-1, descending=True, stable=True)    # slot ids by rank
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(T * J, device=k.device).expand(B, -1))
    return rank.view(B, T, J), sent.sum((1, 2))


def place(rule, k, w, q, n_sub, sym_per_sub, J, generator=None):
    """
    Cell index of every symbol of every slot on the S x L grid: idx [B, T, J, L] in
    [0, S*L). Unsent slots point to cell 0 (they are masked at the receiver).
    q [B, S] sub-channel quality (used only by the CQI rules).
    """
    B, T = k.shape
    S, L = n_sub, sym_per_sub
    dev = k.device
    k = k.round().long().float()
    n_tot = k.sum(-1)
    if int(n_tot.max()) > S:
        raise ValueError(f"{int(n_tot.max())} tokens do not fit {S} sub-channels")
    slot_mode = {"fixed": "frame", "interleave": "frame", "random": "random", "best": "random",
                 "sorted": "importance", "reverse": "importance", "best_interleave": "importance"}[rule]
    rank, n = _slot_rank(k, w, J, slot_mode, generator)                       # [B, T, J], [B]
    s_idx = torch.arange(L, device=dev).view(1, 1, 1, L)

    if rule == "interleave":       # spread the n*L used symbols evenly over all S*L uses
        m = s_idx * n.view(B, 1, 1, 1) + rank.unsqueeze(-1)                   # symbol number
        cell = torch.div(m * S * L, (n * L).clamp(min=1).view(B, 1, 1, 1), rounding_mode="floor")
        sent = rank.unsqueeze(-1) < n.view(B, 1, 1, 1)
        return torch.where(sent, cell, torch.zeros_like(cell)).clamp(max=S * L - 1)

    if rule == "fixed":
        sub_order = torch.arange(S, device=dev).expand(B, S)
    elif rule == "random":
        sub_order = torch.rand((B, S), generator=generator).argsort(-1).to(dev)
    else:                          # CQI rules: strongest sub-channels first
        sub_order = q.to(dev).argsort(-1, descending=True)

    if rule == "best_interleave":  # symbols of a token on different chosen sub-channels
        c = s_idx * n.view(B, 1, 1, 1) + rank.unsqueeze(-1)                   # [B, T, J, L]
        pos_sub = torch.div(c, L, rounding_mode="floor")
        pos = c % L
        sent = rank.unsqueeze(-1) < n.view(B, 1, 1, 1)
        pos_sub = torch.where(sent, pos_sub, torch.zeros_like(pos_sub)).clamp(max=S - 1)
        sub = sub_order.gather(1, pos_sub.reshape(B, -1)).view(B, T, J, L)
        cell = sub * L + pos
        return torch.where(sent, cell, torch.zeros_like(cell))

    r = rank
    if rule == "reverse":          # most important on the weakest of the n strongest
        r = (n.view(B, 1, 1) - 1 - rank).clamp(min=0)
    sent = rank < n.view(B, 1, 1)
    r = torch.where(sent, r, torch.zeros_like(r)).clamp(max=S - 1)
    sub = sub_order.gather(1, r.reshape(B, -1)).view(B, T, J)                  # whole token
    cell = sub.unsqueeze(-1) * L + s_idx
    return torch.where(sent.unsqueeze(-1), cell, torch.zeros_like(cell))


def mapped_realization(h, n0, idx):
    """Gather the grid [B, S, L] at the cells idx [B, T, J, L] -> Realization for the slot grid."""
    B = h.shape[0]
    flat = idx.reshape(B, -1)
    def take(z):                   # gather real and imaginary parts separately (complex-safe)
        z = z.reshape(B, -1)
        return torch.complex(z.real.gather(1, flat), z.imag.gather(1, flat)).view(idx.shape)
    return Realization.from_arrays(take(h), take(n0), "subchannels")


def check_placement(idx, k, S, L):
    """Every sent symbol gets its own channel use: no two sent symbols share a cell."""
    B, T, J, _ = idx.shape
    j = torch.arange(1, J + 1, device=idx.device)
    sent = (j.view(1, 1, J) <= k.round().long().unsqueeze(-1)).unsqueeze(-1).expand_as(idx)
    for b in range(B):
        cells = idx[b][sent[b]]
        if cells.numel() == 0:
            continue
        if cells.numel() != cells.unique().numel() or int(cells.max()) >= S * L or int(cells.min()) < 0:
            return False
    return True


# ── evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_placement(model, loader, cfg, seed, device, grid_model="block", n_sub=16,
                       rules=RULES, counts=("allocator", "equal"), snrs=None, priorities=None,
                       split="test", check=True):
    """
    One row per (sentence, SNR, priority, count method, rule). Every rule and count method
    of a (batch, SNR) sees the SAME grid of fades and noise, so differences are paired.
    """
    from tokenalloc import policies as P
    from tokenalloc.evaluate import _records
    from tokenalloc.model import SYMBOLS_PER_TOKEN

    model.eval()
    L = SYMBOLS_PER_TOKEN
    cap = cfg["cap"]
    channel = cfg["eval"]["channels"][0]
    snrs = snrs if snrs is not None else cfg["eval"]["snrs"]
    priorities = priorities or [[1 / 3, 1 / 3, 1 / 3]]
    if cap > n_sub:
        raise ValueError(f"cap {cap} tokens does not fit {n_sub} sub-channels")
    frames = []
    for bi, batch in enumerate(loader):
        batch = {kk: v.to(device) for kk, v in batch.items()}
        cls, task_out = model.encode(batch["input_ids"], batch["attention_mask"])
        B = cls.shape[0]
        for s in snrs:
            g = eval_generator(cfg["noise_seed"] + 101, f"{grid_model}{n_sub}", s, bi)
            h, n0 = draw_grid(B, n_sub, L, grid_model, g)
            h, n0 = h.to(device), n0.to(device)
            q = subchannel_quality(h)
            snr = torch.full((B,), float(s), device=device)
            for w_list in priorities:
                w = torch.tensor(w_list, device=device, dtype=torch.float32).expand(B, 3)
                ks = {}
                if "allocator" in counts:
                    a = model.allocate(cls, task_out, snr, channel, w, cap)
                    ks["allocator"] = (a["k_hard"], a["power_scores"])
                if "equal" in counts:
                    ks["equal"] = (P.equal_split(cap, B, max_tokens=model.Jmax, device=device), None)
                for cname, (k, ps) in ks.items():
                    for rule in rules:
                        rng = torch.Generator().manual_seed(int(cfg["noise_seed"]) * 1000 + bi * 37
                                                            + int(round(10 * s)) + 7)
                        idx = place(rule, k, w, q, n_sub, L, model.J, rng)
                        if check and bi == 0 and not check_placement(idx, k, n_sub, L):
                            raise RuntimeError(f"placement {rule} reuses a channel use")
                        real = mapped_realization(h, n0, idx)
                        out = model.transmit_decode(task_out, snr, real, k, power_scores=ps)
                        meta = {"pipeline": "tokenalloc", "seed": seed, "split": split,
                                "channel": f"{channel}-{grid_model}{n_sub}", "snr_db": float(s),
                                "cap": cap, "counts": cname, "rule": rule, "method": f"{cname}+{rule}"}
                        frames.append(_records(meta, batch, out, w_list))
    df = pd.concat(frames, ignore_index=True)
    df["acc_mean"] = df[["correct_S", "correct_F", "correct_E"]].mean(axis=1) * 100
    df["acc_weighted"] = (df.w_S * df.correct_S + df.w_F * df.correct_F + df.w_E * df.correct_E) * 100
    return df


def add_rule_oracle(df):
    """
    Hindsight choice among the rules of each count method: per sentence, SNR, priority and
    seed, the rule with the lowest weighted cross-entropy. Sees the noise: a bound on what
    choosing among these rules could give, not a method.
    """
    key = ["seed", "channel", "snr_db", "sentence_id", "w_S", "w_F", "w_E", "counts"]
    d = df.copy()
    d["wce"] = d.w_S * d.ce_S + d.w_F * d.ce_F + d.w_E * d.ce_E
    best = d.loc[d.groupby(key)["wce"].idxmin()].copy()
    best["rule"] = "oracle_rules"
    best["method"] = best["counts"] + "+oracle_rules"
    return pd.concat([df, best.drop(columns="wce")], ignore_index=True)


def summarize(df, reference="random", metric="acc_mean"):
    """Mean accuracy and symbols per (count method, rule), and the paired difference to the reference rule."""
    from common.stats import paired_bootstrap
    rows = []
    key = ["seed", "channel", "snr_db", "sentence_id", "w_S", "w_F", "w_E"]
    for (cname, rule), sub in df.groupby(["counts", "rule"]):
        r = {"counts": cname, "rule": rule, "symbols": sub.symbols.mean(), metric: sub[metric].mean()}
        ref = df[(df.counts == cname) & (df.rule == reference)]
        if rule != reference and len(ref):
            m = sub[key + [metric]].merge(ref[key + [metric]], on=key, suffixes=("", "_ref"))
            b = paired_bootstrap(m[metric].values, m[f"{metric}_ref"].values, clusters=m.sentence_id.values)
            r.update({"delta": b["delta"], "lo": b["lo"], "hi": b["hi"]})
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["counts", metric], ascending=[True, False])


def per_snr(df, metric="acc_mean"):
    return df.pivot_table(index="snr_db", columns="method", values=metric, aggfunc="mean").round(2)
