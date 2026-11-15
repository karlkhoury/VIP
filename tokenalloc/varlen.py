"""
tokenalloc/varlen.py
────────────────────
Variable-length task tokens: each task t chooses how many task tokens it sends (k_t)
AND how many complex symbols every one of its tokens uses (l_t in {1, 2, 4, 8}).
This is a SEPARATE code path; the paper pipeline (tokenalloc/model.py, 4 symbols per
token) is untouched and stays the default.

Deviation from CLAUDE.md section 3 (L = 4 fixed), approved by the user for this study.

What changes against the paper pipeline
  * channel encoder 768 -> 256 -> 16 reals (8 complex symbols); the first l are sent.
    Warm start from a 4-symbol checkpoint: its 8 outputs become symbols 1-4.
  * energy 1 per SENT symbol of each token (the first l symbols are normalized).
  * unsent symbols are set to zero after zero forcing; the decoder (16 + 4 -> 256 -> 768)
    also receives the length l as a one-hot of its level.
  * channel grid with a symbol axis of 8: one fixed realization per (sentence, task,
    token, symbol) slot, shared by every method. Its first 4 symbols are EXACTLY the
    paper's 4-symbol grid (same generator, drawn first), the last 4 are drawn after.
  * stage 1: nested dropout over tokens AND symbols (random k and random l per
    sentence and task).

With l = 4 everywhere and the warm-started weights, transmit_decode_varlen gives the
same logits as the paper pipeline on the same noise (tests/test_varlen.py).
"""

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.channel import CHANNELS, Realization, complex_to_real, eval_generator, real_to_complex
from common.data import TASKS
from common.utils import make_optimizer, sample_train_snr, set_trainable_layers
from tokenalloc.allocator import token_masks
from tokenalloc.model import SYMBOLS_PER_TOKEN, PerTaskMLP, TokenAllocSystem
from tokenalloc.train import UNIFORM, task_loss

L_MAX = 8                       # most complex symbols one task token can use
LEVELS = (1, 2, 4, 8)           # allowed lengths l_t; level index = log2(l)
N_LEVELS = len(LEVELS)
HEADER_BITS_ICC = 9             # k_t in 1..8 for 3 tasks: 3 bits each
HEADER_BITS_VARLEN = 15         # plus the level of l_t: 2 more bits per task
HEADER_BITS_PER_SYMBOL = 2      # header assumed sent with QPSK, error-free (stated assumption)
GRAD_CLAMP = 3.0                # |x_hat| bound used only in the gradient of the soft symbol mask


def level_of(l: torch.Tensor) -> torch.Tensor:
    """l in {1,2,4,8} -> level index in {0,1,2,3}."""
    return torch.log2(l.float()).round().long()


def header_symbols(bits: int) -> int:
    return -(-bits // HEADER_BITS_PER_SYMBOL)


# ── channel grid with a symbol axis ──────────────────────────────────────────

def extended_realization(shape4, channel, generator=None, device="cpu", l_max=L_MAX):
    """
    shape4 = (B, T, J, 4) of the paper grid. Draws the paper's 4-symbol realization
    first (identical values for the same generator), then l_max - 4 extra symbols per
    slot, and concatenates them along the symbol axis.
    """
    B, T, J, base = shape4
    r1 = Realization((B, T, J, base), channel, generator, device)
    r2 = Realization((B, T, J, l_max - base), channel, generator, device)
    real = copy.copy(r1)
    real.h = torch.cat([r1.h, r2.h], dim=-1)
    real.n0 = torch.cat([r1.n0, r2.n0], dim=-1)
    return real


def slice_realization(real, n_tokens=None, n_symbols=None):
    """Same slots, fewer tokens and/or fewer symbols (same h and noise per slot)."""
    sub = copy.copy(real)
    h, n0 = real.h, real.n0
    if n_tokens is not None:
        h, n0 = h[:, :, :n_tokens], n0[:, :, :n_tokens]
    if n_symbols is not None:
        h, n0 = h[..., :n_symbols], n0[..., :n_symbols]
    sub.h, sub.n0 = h, n0
    return sub


# ── the variable-length system ───────────────────────────────────────────────

class VarLenSystem(TokenAllocSystem):
    """
    The paper system with a variable-length channel coder. The inherited `allocator`
    (count scores) is kept: it is the ICC allocator retrained on this pipeline
    (k only, l = 4), see tokenalloc/varlen_alloc.py.
    """

    def __init__(self, bert, alloc_cfg: dict, tokens_per_task: int = 4, max_tokens_per_task: int = None):
        super().__init__(bert, alloc_cfg, tokens_per_task, max_tokens_per_task)
        H = self.encoder.hidden
        self.L_max = L_MAX
        self.ch_encoder = PerTaskMLP(self.T, H, 256, 2 * L_MAX)                 # 768 -> 256 -> 16
        self.ch_decoder = PerTaskMLP(self.T, 2 * L_MAX + N_LEVELS, 256, H)      # 16 + 4 -> 256 -> 768

    # warm start ---------------------------------------------------------------
    def warm_start(self, state: dict):
        """
        Load a paper (4-symbol) checkpoint. Everything except the channel coder is
        copied as is; the coder's 8 reals [re1..re4, im1..im4] become the reals of
        symbols 1-4 in the 16-real layout [re1..re8, im1..im8]. Decoder inputs of
        symbols 5-8 and of the length one-hot start at zero, so with l = 4 the
        warm-started system equals the paper system.
        """
        L = SYMBOLS_PER_TOKEN
        rest = {k: v for k, v in state.items()
                if not k.startswith(("ch_encoder.", "ch_decoder.", "allocator."))}
        missing, unexpected = self.load_state_dict(rest, strict=False)
        assert not unexpected, unexpected
        rows = list(range(L)) + list(range(L_MAX, L_MAX + L))       # new positions of old reals
        with torch.no_grad():
            for t in range(self.T):
                enc, dec = self.ch_encoder.nets[t], self.ch_decoder.nets[t]
                pe, pd_ = f"ch_encoder.nets.{t}.", f"ch_decoder.nets.{t}."
                enc[0].weight.copy_(state[pe + "0.weight"])
                enc[0].bias.copy_(state[pe + "0.bias"])
                enc[2].weight[rows] = state[pe + "2.weight"]
                enc[2].bias[rows] = state[pe + "2.bias"]
                dec[0].weight.zero_()
                dec[0].weight[:, rows] = state[pd_ + "0.weight"]
                dec[0].bias.copy_(state[pd_ + "0.bias"])
                dec[2].weight.copy_(state[pd_ + "2.weight"])
                dec[2].bias.copy_(state[pd_ + "2.bias"])
        return missing

    # channel grid ---------------------------------------------------------------
    def realization(self, batch_size, channel, generator=None, device="cpu"):
        return extended_realization((batch_size, self.T, self.J, SYMBOLS_PER_TOKEN), channel, generator, device)

    # tokens -> received token vectors ------------------------------------------
    def decode_tokens(self, task_out, snr_db, real, l_hard, len_soft=None, tau=None):
        """
        task_out [B, T, J, H], l_hard [B, T] in {1,2,4,8}. Every token of task t uses
        its first l_t symbols. Returns the decoder outputs r [B, T, J, H].
        len_soft [B, T] (optional, Method A): soft length 2^m_t; the symbol mask then
        carries a straight-through gradient (forward value = hard mask).
        """
        tau = self.tau if tau is None else tau
        pos = torch.arange(1, L_MAX + 1, device=task_out.device, dtype=task_out.dtype)
        hard = (pos <= l_hard.unsqueeze(-1)).to(task_out.dtype)                 # [B, T, 8]
        x = real_to_complex(self.ch_encoder(task_out))                          # [B, T, J, 8]
        on = hard[:, :, None, :]
        energy = ((x.real ** 2 + x.imag ** 2) * on).sum(-1, keepdim=True) / on.sum(-1, keepdim=True)
        # energy 1 per SENT symbol. The channel acts on each symbol separately, so passing
        # the unsent positions too changes nothing at the sent ones; it only gives the
        # soft symbol mask (Method A) the value a symbol WOULD have had if it were sent.
        x = x / torch.sqrt(energy + 1e-8)
        x_hat = real.apply(x, snr_db)                                           # ZF output
        if len_soft is None:
            x_hat = x_hat * on                                                  # unsent symbols -> 0
        else:
            soft = torch.sigmoid((len_soft.unsqueeze(-1) - pos + 0.5) / tau)[:, :, None, :]
            mag = x_hat.abs().clamp_min(1e-12)
            clamped = x_hat * (mag.clamp(max=GRAD_CLAMP) / mag)               # finite gradient in deep fades
            x_hat = x_hat * on + (soft - soft.detach()) * clamped.detach()
        lvl = F.one_hot(level_of(l_hard), N_LEVELS).to(task_out.dtype)          # [B, T, 4]
        lvl = lvl[:, :, None, :].expand(-1, -1, x_hat.shape[2], -1)
        return self.ch_decoder(torch.cat([complex_to_real(x_hat), lvl], dim=-1))

    def transmit_decode_varlen(self, task_out, snr_db, real, k_hard, l_hard, c_soft=None, len_soft=None):
        """
        k_hard, l_hard [B, T]. With c_soft / len_soft (Method A) the token and symbol
        masks carry straight-through gradients; otherwise they are plain 0/1.
        """
        if c_soft is None:
            j = torch.arange(1, self.J + 1, device=task_out.device)
            m = (j <= k_hard.unsqueeze(-1)).float()
        else:
            m = token_masks(c_soft, k_hard, self.J, self.tau)
        r = self.decode_tokens(task_out, snr_db, real, l_hard, len_soft)
        pooled = self.pool(r, m)
        return {"logits": self.task_logits(pooled), "k": k_hard, "l": l_hard,
                "power": torch.ones_like(k_hard), "symbols": (k_hard * l_hard).sum(-1)}


# ── stage 1: nested dropout over tokens and symbols ──────────────────────────

def random_lengths(B, T, generator=None, device="cpu"):
    idx = torch.randint(0, N_LEVELS, (B, T), generator=generator)
    return torch.tensor(LEVELS, dtype=torch.float32)[idx].to(device)


def nested_forward(model, batch, channel, snr_db, generator=None):
    cls, task_out = model.encode(batch["input_ids"], batch["attention_mask"])
    B = cls.shape[0]
    real = model.realization(B, channel, generator, device=cls.device)
    k = torch.randint(1, model.J + 1, (B, model.T), generator=generator).float().to(cls.device)
    l = random_lengths(B, model.T, generator, cls.device)
    return model.transmit_decode_varlen(task_out, snr_db, real, k, l)


@torch.no_grad()
def validate_varlen(model, loader, cfg, device):
    """Fixed-noise validation: random SNR, k and l from a fixed seed per batch."""
    model.eval()
    tot, n = 0.0, 0
    lo, hi = cfg["train"].get("snr_range", [-10, 10])
    for bi, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        B = batch["labels"].shape[0]
        for ch in cfg["train"].get("channels", list(CHANNELS)):
            g = eval_generator(cfg["noise_seed"] + 7, ch, 0.0, bi)
            snr = (torch.rand(B, generator=g) * (hi - lo) + lo).to(device)
            out = nested_forward(model, batch, ch, snr, generator=g)
            loss, _ = task_loss(out["logits"], batch["labels"], torch.tensor(UNIFORM, device=device),
                                {t: None for t in TASKS})
            tot += loss.item() * B
            n += B
    model.train()
    return tot / max(n, 1)


def train_varlen_pipeline(model, loaders, class_w, cfg, seed, device, log):
    """Stage 1 of the variable-length pipeline (whole model, nested dropout on k and l)."""
    tr = cfg["train"]
    pyrng = random.Random(seed)
    set_trainable_layers(model.encoder.bert, cfg["encoder"].get("unfreeze_last_n", -1))
    opt = make_optimizer(model, model.encoder.bert, tr.get("lr_encoder", 2e-5), tr.get("lr_other", 1e-3))
    channels = tr.get("channels", list(CHANNELS))
    max_steps = tr.get("max_steps_per_epoch")
    best, best_state, history = float("inf"), None, []
    epochs = cfg["varlen"].get("stage1_epochs", 6)
    for ep in range(1, epochs + 1):
        model.train()
        tot, steps, syms = 0.0, 0, 0.0
        for step, batch in enumerate(loaders["train"]):
            if max_steps and step >= max_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            B = batch["labels"].shape[0]
            snr = sample_train_snr(B, tr.get("snr_range", [-10, 10]), device)
            out = nested_forward(model, batch, pyrng.choice(channels), snr)
            loss, _ = task_loss(out["logits"], batch["labels"], torch.tensor(UNIFORM, device=device), class_w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot, steps, syms = tot + loss.item(), steps + 1, syms + out["symbols"].float().mean().item()
        val = validate_varlen(model, loaders["val"], cfg, device)
        history.append({"phase": "varlen_stage1", "epoch": ep, "train_loss": tot / max(steps, 1),
                        "avg_symbols": syms / max(steps, 1), "val_loss": val})
        log(f"  [varlen {ep}/{epochs}] train={tot / max(steps, 1):.4f} val={val:.4f}")
        if val < best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


# ── measured loss grid: CE of every (k, l) for every task, one channel draw ──

def decode_tokens_any(model, task_out, snr_db, real, level_idx):
    """
    Decoder outputs when every token is sent with LEVELS[level_idx] symbols.
    Works for the variable-length system and for the paper system (l = 4 only).
    """
    B, T = task_out.shape[:2]
    if isinstance(model, VarLenSystem):
        l = torch.full((B, T), float(LEVELS[level_idx]), device=task_out.device)
        return model.decode_tokens(task_out, snr_db, real, l)
    from common.channel import normalize_energy
    x = normalize_energy(real_to_complex(model.ch_encoder(task_out)))
    return model.ch_decoder(complex_to_real(real.apply(x, snr_db)))


@torch.no_grad()
def loss_grid(model, task_out, labels, snr_db, real, class_w, levels_idx=range(N_LEVELS), n_k=8):
    """
    task_out [B, T, >=n_k, H]; real covers the same first n_k token slots.
    Returns ce, correct [B, T, n_k, len(levels_idx)]: entry (k-1, i) is the loss of
    task t when it sends its first k tokens with LEVELS[levels_idx[i]] symbols each.
    Equal to transmit_decode(_varlen) with those counts on the same slots: a token's
    decoder output does not depend on how many other tokens are sent.
    """
    t8 = task_out[:, :, :n_k]
    real = slice_realization(real, n_tokens=n_k)
    B, T = t8.shape[:2]
    ces, cors = [], []
    j = torch.arange(1, n_k + 1, device=t8.device)
    for li in levels_idx:
        r = decode_tokens_any(model, t8, snr_db, real, li)
        ce_l, cor_l = [], []
        for k in range(1, n_k + 1):
            m = (j <= k).float().expand(B, T, n_k)
            logits = model.task_logits(model.pool(r, m))
            ce_l.append(torch.stack([F.cross_entropy(logits[t], labels[:, t], weight=class_w.get(n),
                                                     reduction="none") for t, n in enumerate(TASKS)], -1))
            cor_l.append(torch.stack([(logits[t].argmax(-1) == labels[:, t]).float() for t in range(T)], -1))
        ces.append(torch.stack(ce_l, dim=-1))                                   # [B, T, n_k]
        cors.append(torch.stack(cor_l, dim=-1))
    return torch.stack(ces, -1), torch.stack(cors, -1)


def grid_costs(levels_idx=range(N_LEVELS), n_k=8, device="cpu"):
    """Symbols of every grid cell: [n_k, n_levels], entry (k-1, i) = k * LEVELS[i]."""
    k = torch.arange(1, n_k + 1, device=device, dtype=torch.float32)[:, None]
    l = torch.tensor([LEVELS[i] for i in levels_idx], device=device, dtype=torch.float32)[None, :]
    return k * l


