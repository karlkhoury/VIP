"""
tokenalloc/varlen_eval.py
─────────────────────────
Test evaluation for the variable-length study (Methods A and B and their baselines).

Same protocol as tokenalloc/evaluate.py: the encoder runs once per batch; for every
channel and SNR ONE fixed realization is drawn with common.channel.eval_generator
(noise_seed, channel, SNR, batch), shared by every method and every seed. On the
variable-length pipeline the realization has 8 symbols per slot and its first 4 are
the paper's grid, so the equal split and every l = 4 decision see the same h and noise
as in the paper.

Methods (strings in the config, `@lam` sets the price per symbol of a decision rule):
  equal                 6/5/5 tokens, l = 4 (64 symbols)
  icc_published         paper pipeline + the paper's allocator (Phase 0 only)
  icc                   ICC allocator (k only, l = 4) retrained on the new pipeline
  ext                   Method A, extended allocator
  pred_greedy@lam       Method B: predictor -> running min -> greedy with skip
  pred_exact@lam        predictor -> running min -> brute force
  pred_<variant>@lam    other predictors (snr_only, tailsum, valfit, crossfit, h32, ...)
  oracle_greedy@lam     greedy on this sentence's MEASURED losses (realized noise, test labels)
  oracle_exact@lam      brute force on the measured losses
  grid                  every uniform setting (k tokens, l symbols for all tasks): the
                        saturation map of the new pipeline (method grid_k{k}_l{l})

Extra columns against the paper logs: l_S, l_F, l_E, symbols_header (payload + header,
header sent with QPSK: 9 bits = 5 symbols for count-only decisions, 15 bits = 8 symbols
when l is chosen too; 0 for the fixed equal split), repaired (Method A cap repair),
greedy_steps, lam, cew_S/F/E (class-weighted CE, the objective's loss), n_max.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common.channel import eval_generator
from common.data import TASKS
from tokenalloc import policies as P
from tokenalloc.evaluate import _records
from tokenalloc.model import SYMBOLS_PER_TOKEN
from tokenalloc.predictor import exact, greedy, running_min
from tokenalloc.varlen import (HEADER_BITS_ICC, HEADER_BITS_VARLEN, LEVELS, VarLenSystem, header_symbols,
                               loss_grid)
from tokenalloc import varlen_alloc as VA

KEYS = ("S", "F", "E")


def parse(name):
    """'pred_greedy@0.00125' -> ('pred_greedy', 0.00125); 'equal' -> ('equal', None)."""
    if "@" in name:
        a, b = name.split("@")
        return a, float(b)
    return name, None


def send(model, task_out, snr, real, k, l):
    if isinstance(model, VarLenSystem):
        return model.transmit_decode_varlen(task_out, snr, real, k, l)
    if not torch.all(l == SYMBOLS_PER_TOKEN):
        raise ValueError("the paper pipeline sends 4 symbols per token only")
    return model.transmit_decode(task_out, snr, real, k)


def _rows(meta, batch, out, w, l, header_bits, class_w, extra=None):
    df = _records(meta, batch, out, w)
    for i, key in enumerate(KEYS):
        df[f"l_{key}"] = l[:, i].cpu().numpy().astype(np.int8)
        df[f"cew_{key}"] = F.cross_entropy(out["logits"][i], batch["labels"][:, i],
                                           weight=class_w.get(TASKS[i]), reduction="none").cpu().numpy()
    df["symbols_header"] = df["symbols"].astype(np.int32) + header_symbols(header_bits)
    for c, v in (extra or {}).items():
        df[c] = v.cpu().numpy() if torch.is_tensor(v) else v
    return df


@torch.no_grad()
def evaluate_varlen(model, loader, cfg, seed, device, class_w, split="test",
                    allocators=None, predictors=None):
    """
    allocators: {"icc": (alloc, "icc"), "ext": (alloc, "ext"), "icc_published": (None, "paper")}
    predictors: {"greedy-family name": (LossPredictor, levels)}, e.g. {"pred": ..., "pred_snr_only": ...}
    cfg["eval"]["blocks"]: list of {snrs, priorities, methods}.
    """
    model.eval()
    vl = cfg["varlen"]
    n_max = int(vl["n_max"])
    levels_full = list(vl.get("levels", range(len(LEVELS))))
    allocators, predictors = allocators or {}, predictors or {}
    frames = []
    for bi, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        cls, task_out = model.encode(batch["input_ids"], batch["attention_mask"])
        B = cls.shape[0]
        labels = batch["labels"]
        for blk in cfg["eval"]["blocks"]:
            methods = blk["methods"]
            for ch in cfg["eval"]["channels"]:
                for s in blk["snrs"]:
                    g = eval_generator(cfg["noise_seed"], ch, s, bi)
                    real = model.realization(B, ch, g, device)
                    snr = torch.full((B,), float(s), device=device)
                    base = {"pipeline": "varlen" if isinstance(model, VarLenSystem) else "tokenalloc",
                            "seed": seed, "split": split, "channel": ch, "snr_db": float(s),
                            "cap": n_max // SYMBOLS_PER_TOKEN, "n_max": n_max}
                    need_grid = any(parse(m)[0].startswith("oracle") or m == "grid" for m in methods)
                    grid = cor = None
                    if need_grid:
                        grid, cor = loss_grid(model, task_out, labels, snr, real, class_w, levels_full)
                    if "grid" in methods:
                        frames.append(_grid_rows(base, batch, grid, cor, levels_full))
                    pcache = {}
                    for w_list in blk["priorities"]:
                        w = torch.tensor(w_list, device=device, dtype=torch.float32).expand(B, 3)
                        for name in methods:
                            if name == "grid":
                                continue
                            kind, lam = parse(name)
                            extra = {"lam": np.nan if lam is None else lam}
                            hdr = HEADER_BITS_ICC
                            if kind == "equal":
                                k = P.equal_split(n_max // SYMBOLS_PER_TOKEN, B, max_tokens=model.Jmax, device=device)
                                l = torch.full_like(k, float(SYMBOLS_PER_TOKEN))
                                hdr = 0
                            elif kind == "icc_published":
                                a = model.allocate(cls, task_out, snr, ch, w, n_max // SYMBOLS_PER_TOKEN)
                                k = a["k_hard"]
                                l = torch.full_like(k, float(SYMBOLS_PER_TOKEN))
                            elif kind in ("icc", "ext"):
                                alloc, mode = allocators[kind]
                                a = VA.allocate(model, alloc, mode, cls, snr, ch, w, n_max)
                                k, l = a["k_hard"], a["l_hard"]
                                extra["repaired"] = a["repaired"].to(torch.int8)
                                hdr = HEADER_BITS_VARLEN if mode == "ext" else HEADER_BITS_ICC
                            elif kind.startswith("oracle"):
                                k, l, extra = _decide(kind.split("_", 1)[1], running_min(grid), w, n_max, lam,
                                                      levels_full, extra)
                                hdr = _hdr(levels_full)
                            elif kind.startswith("pred"):
                                rule = "exact" if kind.endswith("_exact") else "greedy"
                                pname = kind[:-len("_exact")] if rule == "exact" else kind.replace("_greedy", "")
                                pred, levels = predictors[pname]
                                if pname not in pcache:
                                    pcache[pname] = running_min(pred(cls, snr))
                                k, l, extra = _decide(rule, pcache[pname], w, n_max, lam, levels, extra)
                                hdr = _hdr(levels)
                            else:
                                raise ValueError(f"unknown method {name!r}")
                            out = send(model, task_out, snr, real, k, l)
                            frames.append(_rows({**base, "method": name}, batch, out, w_list, l, hdr,
                                                class_w, extra))
    return pd.concat(frames, ignore_index=True)


def _hdr(levels):
    return HEADER_BITS_VARLEN if len(levels) > 1 else HEADER_BITS_ICC


def _decide(rule, grid, w, n_max, lam, levels, extra):
    if rule == "greedy":
        k, l, steps = greedy(grid, w, n_max, lam, levels)
        extra = {**extra, "greedy_steps": steps.to(torch.int16)}
    elif rule == "exact":
        k, l = exact(grid, w, n_max, lam, levels)
    else:
        raise ValueError(rule)
    return k, l, extra


def _grid_rows(base, batch, grid, cor, levels):
    """Uniform settings from the measured grid (no extra transmission needed)."""
    n = batch["labels"].shape[0]
    rows = []
    for ki in range(grid.shape[2]):
        for li, lv in enumerate(levels):
            l = LEVELS[lv]
            d = {**base, "method": f"grid_k{ki + 1}_l{l}", "sentence_id": batch["sentence_id"].cpu().numpy(),
                 "symbols": np.full(n, 3 * (ki + 1) * l), "w_S": 1 / 3, "w_F": 1 / 3, "w_E": 1 / 3}
            for t, key in enumerate(KEYS):
                d[f"correct_{key}"] = cor[:, t, ki, li].cpu().numpy().astype(np.int8)
                d[f"cew_{key}"] = grid[:, t, ki, li].cpu().numpy()
                d[f"k_{key}"], d[f"l_{key}"] = ki + 1, l
            rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)
