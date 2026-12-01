"""
tokenalloc/ofdm.py
──────────────────
Task tokens on an OFDM resource grid (journal extension, Section VII of the paper).

Deviation from CLAUDE.md §4 (approved for the journal extension): the channel is an OFDM
symbol of S*L = 64 subcarriers instead of i.i.d. fading on every symbol, and the transmitter
may know the quality of every sub-channel (sub-band CQI).

How OFDM-based deep JSCC is built in the literature (Yang, Bian, Kim, IEEE TCCN 2022):
the encoder output is reshaped, in order, onto the subcarriers of OFDM symbols; IFFT and a
cyclic prefix (CP) longer than the channel; a multipath channel (8 Rayleigh taps, exponential
power delay profile); CP removal and FFT; one-tap equalization per subcarrier; decoder. All of
it is differentiable, so the system is trained end to end over the multipath channel. With
CP >= taps, IFFT -> channel -> FFT is EXACTLY y_f = H_f x_f + n_f per subcarrier, with H the
DFT of the taps (tests/test_ofdm.py checks this against a time-domain simulation). We therefore
simulate the frequency domain directly.

How it is transferred to the task-token pipeline:
  * one task token = L = 4 complex symbols = one sub-channel of 4 adjacent subcarriers;
    the cap of 16 tokens fills the S = 16 sub-channels of one 64-subcarrier OFDM symbol;
  * grid "tdl": the literature channel (8 taps, decay 4, FFT over 64 subcarriers);
    grid "block": one independent Rayleigh coefficient per sub-channel (idealized sub-band model);
  * zero forcing per subcarrier, perfect CSI at the receiver (as in the paper);
  * the receiver (channel encoders, SNR-aware channel decoders, pooling, heads) is retrained on
    the OFDM grid with FinBERT and the task tokens frozen (cached features). It reads, for every
    received symbol, the SNR after equalization (gamma |H_f|^2), which it knows from its CSI.

Methods (all on the same grid, noise and test sentences, so differences are paired):
  B0      literature baseline: our architecture WITHOUT the allocator. Equal split (6/5/5 at
          cap 16), tokens mapped in frame order onto the subcarriers (task by task, token by
          token, as the reshape of the literature), no CQI at the transmitter; its own receiver
          trained end to end for exactly this configuration.
  joint   Idea 2: the allocator also sees the 16 sub-channel SNRs sorted in decreasing order,
          the sorted rule places the tokens (most important token w_t/j on the strongest
          sub-channel, weakest sub-channels left empty), and the allocator is trained through
          the rule with the straight-through estimator, receiver frozen.
  diagnostics (shared receiver, free at evaluation): equal+frame, equal+sorted (B3).
  optional: twostep (Idea 1 trained on the OFDM grid: same allocator without the CSI input).

The shared receiver used by `joint` and the diagnostics is trained with random counts and random
placement, so it never sees the sorted rule and does not favour it.
"""

import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.channel import complex_to_real, eval_generator, normalize_energy, real_to_complex
from common.data import TASKS
from common.utils import sample_train_snr
from tokenalloc.allocator import hard_counts, soft_counts, token_masks
from tokenalloc.ib_baseline import NOISE_EMB, snr_aware_decoder
from tokenalloc.model import SYMBOLS_PER_TOKEN
from tokenalloc.placement import draw_grid, mapped_realization, subchannel_quality
from tokenalloc.train import UNIFORM, sample_priority, task_loss

OFDM_TAPS, OFDM_DECAY, OFDM_CP = 8, 4.0, 16          # Yang, Bian, Kim (TCCN 2022)
GRIDS = ("tdl", "block")
OFDM_RULES = ("frame", "random", "sorted")


# ── channel grid ─────────────────────────────────────────────────────────────

def draw_ofdm(batch, n_sub, n_virtual, grid="tdl", generator=None):
    """
    Fading H and unit noise on S real sub-channels of L subcarriers, plus n_virtual extra
    i.i.d. block sub-channels that only UNSENT token slots use (so that the soft-mask gradient
    of a token that is not sent sees a realistic channel). Complex [B, S + n_virtual, L], CPU.
    """
    L = SYMBOLS_PER_TOKEN
    if grid == "tdl":
        h, n0 = draw_grid(batch, n_sub, L, "tdl", generator, taps=OFDM_TAPS, decay=OFDM_DECAY)
    elif grid == "block":
        h, n0 = draw_grid(batch, n_sub, L, "block", generator)
    else:
        raise ValueError(f"unknown OFDM grid {grid!r}; choose from {GRIDS}")
    if n_virtual > 0:
        hv, nv = draw_grid(batch, n_virtual, L, "block", generator)
        h, n0 = torch.cat([h, hv], 1), torch.cat([n0, nv], 1)
    return h, n0


def ofdm_time_domain(x_f, taps, noise_t, cp=OFDM_CP):
    """
    Reference OFDM chain in the time domain (used by the tests only): IFFT, cyclic prefix,
    linear convolution with the taps, time-domain noise, CP removal, FFT.
    x_f [B, N] subcarrier symbols, taps [B, P] (P <= cp + 1), noise_t [B, N + cp]. Returns y_f [B, N].
    """
    B, N = x_f.shape
    x_t = torch.fft.ifft(x_f, dim=-1, norm="ortho")
    s = torch.cat([x_t[:, -cp:], x_t], dim=-1)                               # add CP
    P = taps.shape[-1]
    r = torch.zeros(B, N + cp, dtype=s.dtype)
    for p in range(P):                                                      # y[n] = sum_p g_p s[n - p]
        r[:, p:] += taps[:, p:p + 1] * s[:, :N + cp - p]
    r = r + noise_t
    return torch.fft.fft(r[:, cp:], dim=-1, norm="ortho")                   # remove CP, FFT


# ── placement on the grid ────────────────────────────────────────────────────

def ofdm_place(rule, k, w, q, J, generator=None):
    """
    Cell index of every symbol of every token slot: idx [B, T, J, L] into the extended grid
    [B, S + n_virtual, L] of draw_ofdm (n_virtual >= T*J - (number sent)).

      frame   tokens task by task, token by token on sub-channels 0, 1, 2, ... (literature)
      random  tokens in frame order on a random order of sub-channels
      sorted  tokens by importance w_t / j on the sub-channels by decreasing quality q

    Sent tokens occupy distinct real sub-channels. Unsent slots take the leftover real
    sub-channels (in the same order), then the virtual ones; they are masked at the receiver.
    """
    B, T = k.shape
    S, L, dev = q.shape[1], SYMBOLS_PER_TOKEN, k.device
    j = torch.arange(1, J + 1, device=dev, dtype=torch.float32)
    sent = j.view(1, 1, J) <= k.round().unsqueeze(-1)                         # [B, T, J]
    pos = torch.arange(T * J, device=dev, dtype=torch.float32).view(1, T, J)
    if int(sent.sum((1, 2)).max()) > S:
        raise ValueError(f"more tokens than the {S} sub-channels")
    if rule in ("frame", "random"):
        key = (-pos).expand(B, T, J)
    elif rule == "sorted":                     # w_t / j, ties by task order then position
        key = w.unsqueeze(-1) / j.view(1, 1, J) - 1e-6 * pos
    else:
        raise ValueError(f"unknown rule {rule!r}; choose from {OFDM_RULES}")
    key = torch.where(sent, key, key - 1000.0)                                 # sent tokens first
    order = key.reshape(B, -1).argsort(dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(T * J, device=dev).expand(B, -1))
    if rule == "frame":
        sub_order = torch.arange(S, device=dev).expand(B, S)
    elif rule == "random":
        sub_order = torch.rand((B, S), generator=generator).argsort(-1).to(dev)
    else:
        sub_order = q.to(dev).argsort(dim=-1, descending=True, stable=True)
    ext = torch.cat([sub_order, torch.arange(S, S + T * J, device=dev).expand(B, -1)], dim=1)
    sub = ext.gather(1, rank).view(B, T, J)
    return sub.unsqueeze(-1) * L + torch.arange(L, device=dev).view(1, 1, 1, L)


def csi_features(h, n_sub):
    """Sorted sub-channel gains in dB / 10 (the allocator's view of the grid), [B, S]."""
    q = subchannel_quality(h[:, :n_sub])
    g = (10.0 * torch.log10(q.clamp_min(1e-4))).clamp(-40.0, 15.0) / 10.0
    return g.sort(dim=-1, descending=True).values


# ── receiver ─────────────────────────────────────────────────────────────────

class OFDMReceiver(nn.Module):
    """
    Channel encoders, SNR-aware channel decoders, pooling and heads, started from the stage-1
    pipeline and retrained on the OFDM grid. The decoder of every token reads its 4 equalized
    symbols and an embedding of their post-equalization SNRs (gamma |H_f|^2 in dB).
    """

    def __init__(self, pipeline, slots):
        super().__init__()
        self.T, self.L, self.tau = pipeline.T, SYMBOLS_PER_TOKEN, pipeline.tau
        self.slots = min(slots, pipeline.J)
        self.ch_encoder = copy.deepcopy(pipeline.ch_encoder)
        self.pool = copy.deepcopy(pipeline.pool)
        self.heads = copy.deepcopy(pipeline.heads)
        self.snr_net = nn.Sequential(nn.Linear(self.L, NOISE_EMB), nn.ReLU(), nn.Linear(NOISE_EMB, NOISE_EMB),
                                     nn.ReLU(), nn.Linear(NOISE_EMB, NOISE_EMB), nn.ReLU())
        self.ch_decoder = snr_aware_decoder(pipeline)          # 8 + 16 -> 256 -> 768, from stage 1

    def forward(self, z, snr_db, real, m):
        """z [B, T, slots, H] task-token features, real: Realization [B, T, slots, L], m [B, T, slots]."""
        x = normalize_energy(real_to_complex(self.ch_encoder(z)))             # energy 1 per symbol
        x_hat = real.apply(x, snr_db)                                         # zero forcing
        g = real.h.real ** 2 + real.h.imag ** 2
        snr_sym = (snr_db.view(-1, 1, 1, 1) + 10.0 * torch.log10(g.clamp_min(1e-6))).clamp(-40.0, 40.0) / 10.0
        r = self.ch_decoder(torch.cat([complex_to_real(x_hat), self.snr_net(snr_sym)], dim=-1))
        pooled = self.pool(r, m)
        return [head(pooled[:, t]) for t, head in enumerate(self.heads)]


def ofdm_forward(rx, z, snr, h, n0, k, w, rule, n_sub, generator=None, c_soft=None):
    """Place the tokens, send them over the grid, decode. Same output dict as transmit_decode."""
    q = subchannel_quality(h[:, :n_sub])
    idx = ofdm_place(rule, k, w, q, rx.slots, generator)
    real = mapped_realization(h, n0, idx)
    if c_soft is None:
        j = torch.arange(1, rx.slots + 1, device=z.device)
        m = (j <= k.unsqueeze(-1)).float()
    else:                                                    # straight-through masks for the allocator
        m = token_masks(c_soft, k, rx.slots, rx.tau)
    logits = rx(z, snr, real, m)
    return {"logits": logits, "k": k, "power": torch.ones_like(k), "symbols": k.sum(-1) * SYMBOLS_PER_TOKEN}


# ── allocator that sees the grid (Idea 2) ────────────────────────────────────

class JointAllocator(nn.Module):
    """
    Same score form as the paper: s_t = b_t(u) + softplus(g_t(u)) w_t, where the context u is
    [CLS] + average SNR + (use_csi) the sorted vector of sub-channel gains. The priority enters
    only through the non-negative gain, so Proposition 1 and Corollary 1 hold unchanged.
    use_csi=False is Idea 1 (counts from the average SNR only) trained on the same grid.
    Output layers start at zero: equal soft counts for every input.
    """

    def __init__(self, hidden, n_tasks=3, n_sub=16, use_csi=True, emb=32, width=128):
        super().__init__()
        self.use_csi = use_csi
        self.snr_emb = nn.Sequential(nn.Linear(1, emb), nn.ReLU())
        self.csi_emb = nn.Sequential(nn.Linear(n_sub, emb), nn.ReLU()) if use_csi else None
        self.trunk = nn.Sequential(nn.Linear(hidden + emb * (2 if use_csi else 1), width), nn.ReLU())
        self.count_head = nn.Linear(width, n_tasks)
        self.gain_head = nn.Linear(width, n_tasks)
        for head in (self.count_head, self.gain_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.gain_head.bias, -5.0)

    def forward(self, cls, snr_db, csi, w):
        parts = [cls, self.snr_emb((snr_db / 10.0).view(-1, 1))]
        if self.use_csi:
            parts.append(self.csi_emb(csi))
        u = self.trunk(torch.cat(parts, dim=-1))
        return self.count_head(u) + F.softplus(self.gain_head(u)) * w


def allocate(alloc, cls, snr, h, w, cap, jmax, n_sub):
    scores = alloc(cls, snr, csi_features(h, n_sub), w)
    c = soft_counts(scores, cap, jmax)
    return c, hard_counts(c, cap, w, jmax)


def equal_counts(cap, B, jmax, device):
    base, rem = divmod(min(cap, 3 * jmax), 3)
    k = [base + (1 if t < rem else 0) for t in range(3)]
    return torch.tensor(k, dtype=torch.float32, device=device).expand(B, 3).clone()


def random_counts(B, cap, jmax, generator, device):
    """Random counts with the allocator's range: 1..jmax per task, at most cap in total."""
    z = torch.randn((B, 3), generator=generator) * 1.5
    c = soft_counts(z, cap, jmax)
    return hard_counts(c, cap, torch.full((B, 3), 1 / 3), jmax).to(device)


# ── features ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def cache_features(pipeline, loader, device, slots):
    """FinBERT and the task tokens are frozen: [CLS], the first `slots` task tokens, labels, ids."""
    pipeline.eval()
    out = {"cls": [], "z": [], "y": [], "sid": []}
    for batch in loader:
        c, t = pipeline.encode(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        out["cls"].append(c)
        out["z"].append(t[:, :, :slots].contiguous())
        out["y"].append(batch["labels"].to(device))
        out["sid"].append(batch["sentence_id"].to(device))
    return {k: torch.cat(v) for k, v in out.items()}


def _batches(N, bs):
    return [(s, min(s + bs, N)) for s in range(0, N, bs)]


# ── training ─────────────────────────────────────────────────────────────────

def _rx_counts_and_rule(mode, B, cap, jmax, gen, pyrng, device):
    if mode == "b0":                                   # the literature configuration only
        return equal_counts(cap, B, jmax, device), "frame"
    if pyrng.random() < 0.25:                          # shared: some equal-split batches, then
        return equal_counts(cap, B, jmax, device), "random"
    return random_counts(B, cap, jmax, gen, device), "random"   # random counts, random placement


@torch.no_grad()
def validate_rx(rx, feats, o, mode, device):
    tot, N = 0.0, feats["cls"].shape[0]
    for bi, (s, e) in enumerate(_batches(N, o["batch_size"])):
        z, y = feats["z"][s:e], feats["y"][s:e]
        B = z.shape[0]
        g = eval_generator(o["noise_seed"] + 31, f"ofdm-{o['grid']}{o['n_sub']}-val", 0.0, bi)
        snr = (torch.rand(B, generator=g) * 20.0 - 10.0).to(device)
        h, n0 = draw_ofdm(B, o["n_sub"], 3 * rx.slots, o["grid"], g)
        k, rule = (equal_counts(o["cap"], B, o["jmax"], device), "frame") if mode == "b0" else \
                  (random_counts(B, o["cap"], o["jmax"], g, device), "random")
        w = torch.tensor(UNIFORM, device=device).expand(B, 3)
        out = ofdm_forward(rx, z, snr, h.to(device), n0.to(device), k, w, rule, o["n_sub"], g)
        tot += task_loss(out["logits"], y, w, {n: None for n in TASKS})[0].item() * B
    return tot / N


def train_receiver(pipeline, feats_tr, feats_val, class_w, o, mode, seed, device, log):
    """mode 'shared': random counts and random placement; mode 'b0': equal split in frame order."""
    gen, pyrng = torch.Generator().manual_seed(seed * 7 + (1 if mode == "b0" else 0)), random.Random(seed)
    torch.manual_seed(seed)
    for p in pipeline.parameters():
        p.requires_grad = False
    rx = OFDMReceiver(pipeline, o["jmax"]).to(device)
    opt = torch.optim.AdamW(rx.parameters(), lr=o.get("rx_lr", 1e-3), weight_decay=5e-5)
    best, best_state, hist = float("inf"), None, []
    N = feats_tr["cls"].shape[0]
    for ep in range(1, o["rx_epochs"] + 1):
        rx.train()
        perm = torch.randperm(N, generator=gen).to(device)
        tot, steps = 0.0, 0
        for s, e in _batches(N, o["batch_size"]):
            idx = perm[s:e]
            z, y = feats_tr["z"][idx], feats_tr["y"][idx]
            B = z.shape[0]
            snr = sample_train_snr(B, [-10, 10], device)
            h, n0 = draw_ofdm(B, o["n_sub"], 3 * rx.slots, o["grid"], gen)
            k, rule = _rx_counts_and_rule(mode, B, o["cap"], o["jmax"], gen, pyrng, device)
            w = torch.tensor(UNIFORM, device=device)
            out = ofdm_forward(rx, z, snr, h.to(device), n0.to(device), k, w.expand(B, 3), rule, o["n_sub"], gen)
            loss = task_loss(out["logits"], y, w, class_w)[0]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rx.parameters(), 1.0)
            opt.step()
            tot, steps = tot + loss.item(), steps + 1
        rx.eval()
        val = validate_rx(rx, feats_val, o, mode, device)
        hist.append({"phase": f"rx_{mode}", "epoch": ep, "train_loss": tot / steps, "val_loss": val})
        log(f"  [rx {mode} {ep}/{o['rx_epochs']}] train={tot / steps:.4f} val={val:.4f}")
        if val < best:
            best, best_state = val, {k_: v.detach().cpu().clone() for k_, v in rx.state_dict().items()}
    rx.load_state_dict(best_state)
    rx.eval()
    for p in rx.parameters():
        p.requires_grad = False
    return rx, hist


@torch.no_grad()
def validate_alloc(alloc, rx, feats, o, lam, device):
    """Fixed-noise objective at equal priority: task loss + lam * tokens (as in the paper)."""
    tot, N = 0.0, feats["cls"].shape[0]
    for bi, (s, e) in enumerate(_batches(N, o["batch_size"])):
        c, z, y = feats["cls"][s:e], feats["z"][s:e], feats["y"][s:e]
        B = c.shape[0]
        g = eval_generator(o["noise_seed"] + 37, f"ofdm-{o['grid']}{o['n_sub']}-val", 0.0, bi)
        snr = (torch.rand(B, generator=g) * 20.0 - 10.0).to(device)
        h, n0 = draw_ofdm(B, o["n_sub"], 3 * rx.slots, o["grid"], g)
        h, n0 = h.to(device), n0.to(device)
        w = torch.tensor(UNIFORM, device=device).expand(B, 3)
        _, k = allocate(alloc, c, snr, h, w, o["cap"], o["jmax"], o["n_sub"])
        out = ofdm_forward(rx, z, snr, h, n0, k, w, "sorted", o["n_sub"])
        loss = task_loss(out["logits"], y, w, {n: None for n in TASKS})[0].item()
        tot += (loss + lam * k.sum(-1).mean().item()) * B
    return tot / N


def train_allocator(rx, feats_tr, feats_val, class_w, o, lam, use_csi, seed, device, log):
    """Idea 2 (use_csi=True) or Idea 1 on the grid (False): trained through the sorted rule, rx frozen."""
    gen = torch.Generator().manual_seed(seed * 11 + 5)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    H = feats_tr["cls"].shape[1]
    alloc = JointAllocator(H, 3, o["n_sub"], use_csi=use_csi).to(device)
    opt = torch.optim.AdamW(alloc.parameters(), lr=o.get("alloc_lr", 1e-3), weight_decay=0.01)
    rx.eval()
    best = validate_alloc(alloc, rx, feats_val, o, lam, device)
    best_state = {k_: v.detach().cpu().clone() for k_, v in alloc.state_dict().items()}
    log(f"  [alloc 0] val={best:.4f} (equal start)")
    hist, N = [], feats_tr["cls"].shape[0]
    for ep in range(1, o["alloc_epochs"] + 1):
        perm = torch.randperm(N, generator=gen).to(device)
        tot, toks, steps = 0.0, 0.0, 0
        for s, e in _batches(N, o["batch_size"]):
            idx = perm[s:e]
            c, z, y = feats_tr["cls"][idx], feats_tr["z"][idx], feats_tr["y"][idx]
            B = c.shape[0]
            snr = sample_train_snr(B, [-10, 10], device)
            h, n0 = draw_ofdm(B, o["n_sub"], 3 * rx.slots, o["grid"], gen)
            h, n0 = h.to(device), n0.to(device)
            w = torch.tensor(sample_priority({"mode": "dirichlet", "alpha": 1.0}, rng), device=device,
                             dtype=torch.float32)
            c_soft, k = allocate(alloc, c, snr, h, w.expand(B, 3), o["cap"], o["jmax"], o["n_sub"])
            out = ofdm_forward(rx, z, snr, h, n0, k, w.expand(B, 3), "sorted", o["n_sub"], c_soft=c_soft)
            loss = task_loss(out["logits"], y, w, class_w)[0] + lam * c_soft.sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(alloc.parameters(), 1.0)
            opt.step()
            tot, toks, steps = tot + loss.item(), toks + k.sum(-1).mean().item(), steps + 1
        val = validate_alloc(alloc, rx, feats_val, o, lam, device)
        hist.append({"phase": f"alloc_csi{int(use_csi)}_lam{lam:g}", "epoch": ep, "train_loss": tot / steps,
                     "avg_tokens": toks / steps, "val_loss": val})
        log(f"  [alloc {ep}/{o['alloc_epochs']}] train={tot / steps:.4f} tokens={toks / steps:.2f} val={val:.4f}")
        if val < best:
            best, best_state = val, {k_: v.detach().cpu().clone() for k_, v in alloc.state_dict().items()}
    alloc.load_state_dict(best_state)
    alloc.eval()
    return alloc, hist


# ── evaluation ───────────────────────────────────────────────────────────────

def prio_label(w):
    return "equal" if max(w) - min(w) < 1e-3 else "w=" + "/".join(f"{x:g}" for x in w)


@torch.no_grad()
def evaluate_ofdm(feats, rx_shared, rx_b0, allocs, o, seed, snrs, priorities, device):
    """
    One row per (sentence, SNR, priority, method). Every method of a (batch, SNR) sees the SAME
    OFDM grid of fades and noise, drawn from fixed seeds shared by all training seeds.
    allocs: {name: JointAllocator}; each is evaluated with the sorted rule on the shared receiver.
    """
    from tokenalloc.evaluate import _records
    frames, N = [], feats["cls"].shape[0]
    for bi, (s, e) in enumerate(_batches(N, o["batch_size"])):
        c, z = feats["cls"][s:e], feats["z"][s:e]
        batch = {"labels": feats["y"][s:e], "sentence_id": feats["sid"][s:e]}
        B = c.shape[0]
        for sv in snrs:
            g = eval_generator(o["noise_seed"] + 202, f"ofdm-{o['grid']}{o['n_sub']}", sv, bi)
            h, n0 = draw_ofdm(B, o["n_sub"], 3 * o["jmax"], o["grid"], g)
            h, n0 = h.to(device), n0.to(device)
            snr = torch.full((B,), float(sv), device=device)
            for w_list in priorities:
                w = torch.tensor(w_list, device=device, dtype=torch.float32).expand(B, 3)
                eq = equal_counts(o["cap"], B, o["jmax"], device)
                runs = []
                if rx_b0 is not None:
                    runs.append(("B0", rx_b0, eq, "frame"))
                runs += [("equal+frame", rx_shared, eq, "frame"), ("equal+sorted", rx_shared, eq, "sorted")]
                for name, alloc in allocs.items():
                    _, k = allocate(alloc, c, snr, h, w, o["cap"], o["jmax"], o["n_sub"])
                    runs.append((name, rx_shared, k, "sorted"))
                for name, rx, k, rule in runs:
                    out = ofdm_forward(rx, z, snr, h, n0, k, w, rule, o["n_sub"])
                    meta = {"pipeline": "tokenalloc-ofdm", "seed": seed, "split": "test",
                            "channel": f"ofdm-{o['grid']}{o['n_sub']}", "snr_db": float(sv), "cap": o["cap"],
                            "method": name, "rule": rule, "prio": prio_label(w_list)}
                    frames.append(_records(meta, batch, out, w_list))
    df = pd.concat(frames, ignore_index=True)
    df["acc_mean"] = df[["correct_S", "correct_F", "correct_E"]].mean(axis=1) * 100
    df["acc_weighted"] = (df.w_S * df.correct_S + df.w_F * df.correct_F + df.w_E * df.correct_E) * 100
    return df


def summarize_ofdm(df, reference="B0"):
    """Mean accuracy, symbols and tokens per method, and paired differences to the reference (95% CI)."""
    from common.stats import paired_bootstrap
    key = ["seed", "snr_db", "sentence_id", "prio"]
    rows = []
    for (prio, m), sub in df.groupby(["prio", "method"], sort=False):
        r = {"prio": prio, "method": m, "symbols": sub.symbols.mean(),
             "k_S": sub.k_S.mean(), "k_F": sub.k_F.mean(), "k_E": sub.k_E.mean(),
             "acc_S": 100 * sub.correct_S.mean(), "acc_F": 100 * sub.correct_F.mean(),
             "acc_E": 100 * sub.correct_E.mean(), "acc_mean": sub.acc_mean.mean(),
             "acc_weighted": sub.acc_weighted.mean()}
        ref = df[(df.method == reference) & (df.prio == prio)]
        if m != reference and len(ref):
            mm = sub[key + ["acc_mean", "acc_weighted", "symbols"]].merge(
                ref[key + ["acc_mean", "acc_weighted", "symbols"]], on=key, suffixes=("", "_ref"))
            for met in ("acc_mean", "acc_weighted", "symbols"):
                b = paired_bootstrap(mm[met].values, mm[f"{met}_ref"].values, clusters=mm.sentence_id.values)
                r.update({f"d_{met}": b["delta"], f"lo_{met}": b["lo"], f"hi_{met}": b["hi"]})
        rows.append(r)
    return pd.DataFrame(rows)


def per_snr(df, metric="acc_mean", prio="equal"):
    d = df[df.prio == prio]
    return d.pivot_table(index="snr_db", columns="method", values=metric, aggfunc="mean").round(2)
