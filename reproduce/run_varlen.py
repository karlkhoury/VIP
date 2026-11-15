"""
reproduce/run_varlen.py
───────────────────────
Entry point of the variable-length study (Methods A and B), launched by
reproduce/varlen_runner.py from the two notebooks. The paper's entry point
(reproduce/run_experiment.py) is not modified.

    python -m reproduce.run_varlen --config <path> [--seeds 0 1 2] [--device cpu]

cfg["varlen"]["task"] selects what one run does (every task loads frozen stage-1 weights
except "pipeline" and "fold_pipeline", which train them):

  pipeline       stage 1 of the variable-length pipeline: warm start from the paper's
                 stage-1 model (init_checkpoint), nested dropout over tokens AND symbols.
                 Saves model.pt. Test: the saturation map (grid) and the equal split.
  fold_pipeline  the same, trained from the pretrained encoder on 4 of 5 folds of the
                 training split (cross-fitting, Fix 3). Saves model.pt only.
  stage2         one allocator alone on the frozen pipeline: mode "ext" (Method A) or
                 "icc" (k only, l = 4). Saves allocator.pt. load_allocator: evaluate only.
  predictor      Method B: trains the loss predictors (main, SNR-only, tail-sum, fitted on
                 validation losses for Fix 3, cross-fitted if fold models are given) and
                 evaluates every decision rule and the oracles. Saves predictors.pt and
                 fix3.json.
  phase0         feasibility on the PAPER pipeline with l = 4 (8 settings per task):
                 variance split, predictor widths 32/64/128/256, greedy on predicted vs
                 measured vs the paper's allocator. Saves phase0.json.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from common.data import PhraseBankDataset, class_weights, make_loaders, print_label_distribution
from common.utils import load_config, load_encoder, save_json, set_seed


def _class_w(ds, split, cfg, device):
    return class_weights(ds, split["train"], cfg["train"].get("class_weighted", ["fls", "esg"]), device)


def _load_pipeline(model, path, device, log):
    state = {k: v for k, v in torch.load(path, map_location=device).items() if not k.startswith("allocator.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert all(k.startswith("allocator.") for k in missing) and not unexpected, (missing, unexpected)
    log(f"pipeline from {path}")


def _fold_loaders(ds, split, tok, cfg, seed, fold, n_folds):
    """Training sentences minus fold `fold` (fixed partition of the training split)."""
    from torch.utils.data import DataLoader, Subset
    from common.data import make_collate
    idx = np.array(split["train"])
    part = np.random.default_rng(cfg["varlen"].get("fold_seed", 0)).permutation(len(idx)) % n_folds
    keep = idx[part != fold].tolist()
    collate = make_collate(tok, cfg["data"].get("max_length", 128))
    bs = cfg["train"].get("batch_size", 16)
    g = torch.Generator().manual_seed(seed)
    return {"train": DataLoader(Subset(ds, keep), batch_size=bs, shuffle=True, generator=g, collate_fn=collate),
            "val": DataLoader(Subset(ds, split["val"]), batch_size=bs, shuffle=False, collate_fn=collate)}


def fold_partition(split, cfg, n_folds):
    idx = np.array(split["train"])
    return np.random.default_rng(cfg["varlen"].get("fold_seed", 0)).permutation(len(idx)) % n_folds


def run_once(cfg, seed, out_dir, device, log):
    from tokenalloc.model import TokenAllocSystem
    from tokenalloc.varlen import VarLenSystem, train_varlen_pipeline
    from tokenalloc.varlen_eval import evaluate_varlen

    vl = cfg["varlen"]
    task = vl["task"]
    bert, tok = load_encoder(cfg["encoder"])
    ds, split, loaders = make_loaders(cfg["data"], tok, cfg["train"].get("batch_size", 16), seed)
    cw = _class_w(ds, split, cfg, device)
    J, Jmax = cfg.get("tokens_per_task", 32), cfg.get("max_tokens_per_task", 8)
    splits = cfg["eval"].get("splits", ["test"])

    if task == "phase0":
        return _phase0(cfg, seed, out_dir, device, log, bert, ds, split, loaders, cw)

    model = VarLenSystem(bert, cfg.get("allocator", {}), J, Jmax).to(device)

    if task in ("pipeline", "fold_pipeline"):
        if task == "pipeline":
            path = cfg["init_checkpoint"].format(seed=seed)
            state = torch.load(path, map_location=device)
            model.warm_start({k: v.to(device) for k, v in state.items()})
            log(f"warm start from {path} (paper channel coder -> symbols 1-4)")
            train_loaders = loaders
        else:
            f = int(vl["fold"])
            train_loaders = _fold_loaders(ds, split, tok, cfg, seed, f, int(vl["n_folds"]))
            log(f"fold {f}: training on {len(train_loaders['train'].dataset)} of {len(split['train'])} sentences")
        history = train_varlen_pipeline(model, train_loaders, cw, cfg, seed, device, log)
        torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        if task == "fold_pipeline":
            return pd.DataFrame({"fold": [int(vl["fold"])], "seed": [seed]}), history
        df = pd.concat([evaluate_varlen(model, loaders[s], cfg, seed, device, cw, split=s) for s in splits],
                       ignore_index=True)
        return df, history

    _load_pipeline(model, cfg["varlen_checkpoint"].format(seed=seed), device, log)
    for p in model.parameters():
        p.requires_grad = False

    if task == "stage2":
        from tokenalloc.varlen_alloc import build_allocator, train_stage2
        mode = vl["mode"]
        alloc = build_allocator(model, mode, cfg.get("allocator", {}), Jmax).to(device)
        if cfg.get("load_allocator"):
            path = cfg["load_allocator"].format(seed=seed)
            alloc.load_state_dict(torch.load(path, map_location=device))
            log(f"loaded allocator {path} (no training)")
            history = []
        else:
            log(f"training the {mode} allocator only (lambda = {float(vl['lambda']):g} per symbol, N_max = {vl['n_max']})")
            history = train_stage2(model, alloc, mode, loaders, cw, cfg, seed, device, log)
            torch.save(alloc.state_dict(), os.path.join(out_dir, "allocator.pt"))
        alloc.eval()
        df = pd.concat([evaluate_varlen(model, loaders[s], cfg, seed, device, cw, split=s,
                                        allocators={mode: (alloc, mode)}) for s in splits], ignore_index=True)
        return df, history

    if task == "oracle":     # decisions on the measured losses only (no training)
        df = pd.concat([evaluate_varlen(model, loaders[s], cfg, seed, device, cw, split=s) for s in splits],
                       ignore_index=True)
        return df, []

    if task == "predictor":
        return _predictor(cfg, seed, out_dir, device, log, model, ds, split, loaders, cw)
    raise ValueError(f"unknown varlen task {task!r}")


# ── Method B ─────────────────────────────────────────────────────────────────

def _predictor(cfg, seed, out_dir, device, log, model, ds, split, loaders, cw):
    from tokenalloc.predictor import LossPredictor, TargetSource, fixed_targets, train_predictor
    from tokenalloc.train import cache_features
    from tokenalloc.varlen import VarLenSystem
    from tokenalloc.varlen_eval import evaluate_varlen

    pc, vl = cfg["predictor"], cfg["varlen"]
    levels = list(pc["levels"])
    ch = cfg["train"]["channels"][0]
    bs = int(pc.get("batch_size", 64))
    H = model.encoder.hidden
    # training features in the FIXED order of the split (row i = split["train"][i]), so the
    # cross-fitting folds below index the same sentences
    tr = cache_features(model, _subset_loader(loaders["train"], torch.arange(len(split["train"]))), device)
    va = cache_features(model, loaders["val"], device)
    log(f"  cached features: train {tuple(tr[1].shape)}, val {tuple(va[1].shape)}")
    N = tr[0].shape[0]
    train_src = TargetSource(tr[0], [(model, tr[1], tr[2], torch.arange(N))], cw, levels, ch)
    val_src = TargetSource(va[0], [(model, va[1], va[2], torch.arange(va[0].shape[0]))], cw, levels, ch)
    val_set = fixed_targets(val_src, cfg, bs, draws=int(pc.get("val_draws", 3)))

    variants = {"pred": dict(use_sentence=True, formula="free")}
    for v in pc.get("variants", ["snr_only", "tailsum", "valfit"]):
        variants[f"pred_{v}"] = {"snr_only": dict(use_sentence=False, formula="free"),
                                 "tailsum": dict(use_sentence=True, formula="tailsum"),
                                 "valfit": dict(use_sentence=True, formula="free")}[v]
    preds, history = {}, []
    width = int(pc.get("width", 128))
    for name, kw in variants.items():
        pred = LossPredictor(H, model.T, 8, len(levels), width=width, **kw).to(device)
        if name == "pred_valfit":
            # Fix 3: the same predictor fitted on VALIDATION losses (sentences stage 1 never saw):
            # 80% of the validation sentences for fitting, 20% for epoch selection
            nv = va[0].shape[0]
            perm = torch.randperm(nv, generator=torch.Generator().manual_seed(seed))
            fit, hold = perm[: int(0.8 * nv)], perm[int(0.8 * nv):]
            src = TargetSource(va[0][fit.to(device)], [(model, va[1][fit.to(device)], va[2][fit.to(device)],
                                                        torch.arange(len(fit)))], cw, levels, ch)
            hold_src = TargetSource(va[0][hold.to(device)], [(model, va[1][hold.to(device)],
                                                              va[2][hold.to(device)], torch.arange(len(hold)))],
                                    cw, levels, ch)
            vs = fixed_targets(hold_src, cfg, bs, draws=int(pc.get("val_draws", 3)))
            history += train_predictor(pred, src, vs, cfg, seed, device, log, name)
        else:
            history += train_predictor(pred, train_src, val_set, cfg, seed, device, log, name)
        preds[name] = (pred, levels)

    folds = cfg.get("fold_checkpoints")
    if folds:   # Fix 3, cross-fitting: each training sentence's losses from the fold model that left it out
        part = torch.as_tensor(fold_partition(split, cfg, len(folds)))
        parts = []
        for f, m in enumerate(_fold_models(cfg, folds, seed, device, log)):
            rows = (part == f).nonzero().flatten()
            fe = cache_features(m, _subset_loader(loaders["train"], rows), device)
            parts.append((m, fe[1], fe[2], rows))
        src = TargetSource(tr[0], parts, cw, levels, ch)
        pred = LossPredictor(H, model.T, 8, len(levels), width=width).to(device)
        history += train_predictor(pred, src, val_set, cfg, seed, device, log, "crossfit")
        preds["pred_crossfit"] = (pred, levels)

    torch.save({k: p.state_dict() for k, (p, _) in preds.items()}, os.path.join(out_dir, "predictors.pt"))
    fix3 = _fix3_curves(model, tr, va, cw, levels, ch, cfg, bs)
    save_json(fix3, os.path.join(out_dir, "fix3.json"))
    log(f"  Fix 3 mean loss, train vs val (per task, k=8 l=4 at 0 dB): {fix3['summary']}")
    df = pd.concat([evaluate_varlen(model, loaders[s], cfg, seed, device, cw, split=s, predictors=preds)
                    for s in cfg["eval"].get("splits", ["test"])], ignore_index=True)
    return df, history


def _fold_models(cfg, folds, seed, device, log):
    from tokenalloc.varlen import VarLenSystem
    for path in folds:
        bert, _ = load_encoder(cfg["encoder"])
        m = VarLenSystem(bert, cfg.get("allocator", {}), cfg.get("tokens_per_task", 32),
                         cfg.get("max_tokens_per_task", 8)).to(device)
        _load_pipeline(m, path.format(seed=seed), device, log)
        for p in m.parameters():
            p.requires_grad = False
        m.eval()
        yield m


def _subset_loader(loader, rows):
    """The training loader restricted to `rows` (positions inside the training split), fixed order."""
    from torch.utils.data import DataLoader, Subset
    sub = loader.dataset
    return DataLoader(Subset(sub.dataset, [sub.indices[i] for i in rows.tolist()]),
                      batch_size=loader.batch_size, shuffle=False, collate_fn=loader.collate_fn)


@torch.no_grad()
def _fix3_curves(model, tr, va, cw, levels, ch, cfg, bs, snrs=(-10, -5, 0, 5, 10)):
    """Mean measured loss grid on training vs validation sentences, same SNRs and noise seeds."""
    from tokenalloc.predictor import grid_of
    from common.channel import eval_generator
    out = {}
    for name, (cls, task_out, labels) in (("train", tr), ("val", va)):
        per = {}
        for s in snrs:
            acc = []
            for bi, b in enumerate(range(0, cls.shape[0], bs)):
                sl = slice(b, b + bs)
                B = labels[sl].shape[0]
                g = eval_generator(cfg["noise_seed"] + 31, ch, float(s), bi)
                real = model.realization(B, ch, g, device=cls.device)
                acc.append(grid_of(model, task_out[sl], labels[sl], torch.full((B,), float(s), device=cls.device),
                                   real, cw, levels))
            per[str(s)] = torch.cat(acc).mean(0).cpu().tolist()                  # [T, 8, n_l]
        out[name] = per
    li = levels.index(2) if 2 in levels else 0
    out["levels"] = levels
    out["summary"] = {t: [round(out["train"]["0"][i][7][li], 4), round(out["val"]["0"][i][7][li], 4)]
                      for i, t in enumerate(("sentiment", "fls", "esg"))}
    return out


# ── Phase 0 ──────────────────────────────────────────────────────────────────

def _phase0(cfg, seed, out_dir, device, log, bert, ds, split, loaders, cw):
    """Feasibility on the frozen PAPER pipeline, l = 4, k = 1..8 (24 outputs)."""
    from tokenalloc.model import TokenAllocSystem
    from tokenalloc.predictor import LossPredictor, TargetSource, fixed_targets, train_predictor, variance_split
    from tokenalloc.train import cache_features
    from tokenalloc.varlen_eval import evaluate_varlen

    pc = cfg["predictor"]
    model = TokenAllocSystem(bert, cfg.get("allocator", {}), cfg.get("tokens_per_task", 32),
                             cfg.get("max_tokens_per_task", 8)).to(device)
    _load_pipeline(model, cfg["init_checkpoint"].format(seed=seed), device, log)
    apath = cfg["icc_allocator"].format(seed=seed)
    if os.path.exists(apath):
        model.allocator.load_state_dict(torch.load(apath, map_location=device))
        log(f"paper allocator from {apath}")
        has_icc = True
    else:
        log(f"no paper allocator at {apath}: the icc_published row is skipped")
        has_icc = False
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    levels = [2]
    ch = cfg["train"]["channels"][0]
    bs = int(pc.get("batch_size", 64))
    tr = cache_features(model, loaders["train"], device)
    va = cache_features(model, loaders["val"], device)
    vs = variance_split(model, va, cw, levels, ch, cfg["eval"].get("variance_snrs", [-10, -5, 0, 5, 10]),
                        cfg["noise_seed"], draws=int(pc.get("variance_draws", 4)), batch_size=bs)
    log(f"  variance split (val): SNR {vs['snr_share']:.2f}, sentence {vs['sentence_share']:.2f}, "
        f"channel draw {vs['draw_share']:.2f}")
    N = tr[0].shape[0]
    train_src = TargetSource(tr[0], [(model, tr[1], tr[2], torch.arange(N))], cw, levels, ch)
    val_src = TargetSource(va[0], [(model, va[1], va[2], torch.arange(va[0].shape[0]))], cw, levels, ch)
    val_set = fixed_targets(val_src, cfg, bs, draws=int(pc.get("val_draws", 3)))
    preds, history, summary = {}, [], {}
    H = model.encoder.hidden
    for width in pc.get("widths", [32, 64, 128, 256]):
        pred = LossPredictor(H, model.T, 8, 1, width=width).to(device)
        h = train_predictor(pred, train_src, val_set, cfg, seed, device, log, f"h{width}")
        history += h
        best = min(h, key=lambda r: r["val_mse"]) if h else {"val_mse": float("nan"), "val_regret": float("nan")}
        summary[f"h{width}"] = {"val_mse": best["val_mse"], "val_regret": best["val_regret"]}
        preds[f"pred_h{width}"] = (pred, levels)
    pred = LossPredictor(H, model.T, 8, 1, width=128, use_sentence=False).to(device)
    h = train_predictor(pred, train_src, val_set, cfg, seed, device, log, "snr_only")
    history += h
    best = min(h, key=lambda r: r["val_mse"]) if h else {"val_mse": float("nan"), "val_regret": float("nan")}
    summary["snr_only"] = {"val_mse": best["val_mse"], "val_regret": best["val_regret"]}
    preds["pred_snr_only"] = (pred, levels)
    # the mean grid as a predictor = MSE of predicting with no input at all (reference)
    summary["no_input_mse"] = float(((val_set[2] - val_set[2].mean(0, keepdim=True)) ** 2).mean().item())
    save_json({"seed": seed, "variance_split": vs, "predictors": summary}, os.path.join(out_dir, "phase0.json"))
    torch.save({k: p.state_dict() for k, (p, _) in preds.items()}, os.path.join(out_dir, "predictors.pt"))
    cfg = json.loads(json.dumps(cfg))
    if not has_icc:
        for blk in cfg["eval"]["blocks"]:
            blk["methods"] = [m for m in blk["methods"] if m != "icc_published"]
    df = pd.concat([evaluate_varlen(model, loaders[s], cfg, seed, device, cw, split=s, predictors=preds)
                    for s in cfg["eval"].get("splits", ["test"])], ignore_index=True)
    return df, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds if args.seeds else cfg["seeds"]
    if cfg["data"].get("synthetic"):
        from common.tiny import synthetic_parquet
        synthetic_parquet(cfg["data"]["path"], n=cfg["data"].get("n", 96))
    os.makedirs(cfg["out_dir"], exist_ok=True)
    save_json(cfg, os.path.join(cfg["out_dir"], "config.json"))
    print(f"== {cfg['name']}  task={cfg['varlen']['task']}  N_max={cfg['varlen'].get('n_max')}  "
          f"seeds={seeds}  device={args.device}")
    print_label_distribution(PhraseBankDataset(cfg["data"]["path"]))
    for seed in seeds:
        out_dir = os.path.join(cfg["out_dir"], f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        set_seed(seed)
        t0 = time.time()
        df, history = run_once(cfg, seed, out_dir, args.device, print)
        df.to_csv(os.path.join(out_dir, "per_sentence.csv.gz"), index=False)
        save_json({"seed": seed, "minutes": (time.time() - t0) / 60, "history": history},
                  os.path.join(out_dir, "train_log.json"))
        print(f"seed {seed} done in {(time.time() - t0) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
