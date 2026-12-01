"""
reproduce/run_ofdm.py
─────────────────────
Task tokens on an OFDM grid (journal extension): the literature baseline B0 and the joint
allocator (Idea 2). See tokenalloc/ofdm.py for the model and the methods.

Per seed (finished steps are skipped, so a Colab disconnect loses at most one step):
  1. load the stage-1 pipeline (FinBERT + task tokens) and cache its features;
  2. train the B0 receiver (equal split, frame order: the literature configuration);
  3. train the shared receiver (random counts, random placement);
  4. train the joint allocator for every price lambda (and, with --two_step, Idea 1);
  5. evaluate every method on the same OFDM grids, write seed{n}/eval.parquet.
Then: summary.csv (paired 95% CIs against B0), per-SNR tables.

    python -m reproduce.run_ofdm --run_dir <.../runs_rayleigh/cap16_lam0.005_v2> [--grid tdl|block]
    python -m reproduce.run_ofdm --smoke         (tiny random model on CPU, checks the code path)
"""

import argparse
import json
import os
import tempfile

import pandas as pd
import torch

from common.data import class_weights, make_loaders
from common.utils import load_encoder, set_seed
from tokenalloc.ofdm import (JointAllocator, OFDMReceiver, cache_features, evaluate_ofdm, per_snr,
                             summarize_ofdm, train_allocator, train_receiver)

SNRS = [-15, -10, -5, -2, 0, 2, 5, 10, 15, 20]
PRIORITIES = [[1 / 3, 1 / 3, 1 / 3], [0.1, 0.1, 0.8]]


def build_pipeline(cfg, seed, device, pipeline_path):
    from tokenalloc.model import TokenAllocSystem
    bert, tok = load_encoder(cfg["encoder"])
    ds, split, loaders = make_loaders(cfg["data"], tok, cfg["train"].get("batch_size", 16), seed)
    model = TokenAllocSystem(bert, cfg.get("allocator", {}), cfg.get("tokens_per_task", 4),
                             cfg.get("max_tokens_per_task")).to(device)
    if pipeline_path:
        state = {k: v for k, v in torch.load(pipeline_path, map_location=device).items()
                 if not k.startswith("allocator.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert all(k.startswith("allocator.") for k in missing) and not unexpected, (missing, unexpected)
    cw = class_weights(ds, split["train"], cfg["train"].get("class_weighted", ["esg"]), device)
    return model.eval(), loaders, cw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", help="an allocator run of the paper (its config.json gives cap, data, encoder)")
    p.add_argument("--pipeline", help="pattern with {seed}; default <run_dir>/../pipeline/seed{seed}/model.pt")
    p.add_argument("--grid", default="tdl", choices=["tdl", "block"])
    p.add_argument("--n_sub", type=int, default=16)
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--lambdas", type=float, nargs="*", default=[0.0, 0.005])
    p.add_argument("--two_step", action="store_true", help="also train Idea 1 on the grid (no CSI input)")
    p.add_argument("--rx_epochs", type=int, default=80)
    p.add_argument("--alloc_epochs", type=int, default=30)
    p.add_argument("--snrs", type=float, nargs="*", default=SNRS)
    p.add_argument("--out")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if a.smoke:
        from reproduce.run_placement import smoke_config
        tmp = tempfile.mkdtemp(prefix="ofdm_smoke_")
        cfg, seeds, out = smoke_config(tmp), [0], a.out or os.path.join(tmp, "out")
        pipe_of = lambda s: None
        a.rx_epochs, a.alloc_epochs, a.snrs = 1, 1, [-5.0, 10.0]
    else:
        with open(os.path.join(a.run_dir, "config.json")) as f:
            cfg = json.load(f)
        seeds = a.seeds or cfg["seeds"]
        out = a.out or os.path.join(os.path.dirname(os.path.normpath(a.run_dir)), f"ofdm_{a.grid}{a.n_sub}")
        pat = a.pipeline or os.path.join(os.path.dirname(os.path.normpath(a.run_dir)), "pipeline",
                                         "seed{seed}", "model.pt")
        pipe_of = lambda s: pat.format(seed=s)
    os.makedirs(out, exist_ok=True)
    cap = cfg["cap"]
    jmax = min(cfg.get("max_tokens_per_task") or cfg.get("tokens_per_task", 4), cfg.get("tokens_per_task", 4))
    if cap > a.n_sub:
        raise ValueError(f"cap {cap} does not fit {a.n_sub} sub-channels")
    o = {"grid": a.grid, "n_sub": a.n_sub, "cap": cap, "jmax": jmax, "batch_size": cfg["train"].get("batch_size", 16),
         "noise_seed": cfg.get("noise_seed", 1234), "rx_epochs": a.rx_epochs, "alloc_epochs": a.alloc_epochs}
    with open(os.path.join(out, "settings.json"), "w") as f:
        json.dump({**o, "lambdas": a.lambdas, "two_step": a.two_step, "snrs": a.snrs, "seeds": seeds,
                   "priorities": PRIORITIES, "run_dir": a.run_dir}, f, indent=1)
    print(f"== OFDM study  grid={a.grid}  sub-channels={a.n_sub} x 4 subcarriers  cap={cap}  "
          f"max per task={jmax}  lambdas={a.lambdas}  seeds={seeds}  device={a.device}\n   out={out}")

    frames = []
    for seed in seeds:
        sd = os.path.join(out, f"seed{seed}")
        os.makedirs(sd, exist_ok=True)
        f_eval = os.path.join(sd, "eval.parquet")
        if os.path.exists(f_eval):
            print(f"seed {seed}: evaluation done, loading")
            frames.append(pd.read_parquet(f_eval))
            continue
        set_seed(seed)
        log_lines = []
        def log(msg):
            print(msg, flush=True)
            log_lines.append(msg)
        pipe, loaders, cw = build_pipeline(cfg, seed, a.device, pipe_of(seed))
        log(f"seed {seed}: pipeline {pipe_of(seed)}")
        feats = {s: cache_features(pipe, loaders[s], a.device, jmax) for s in ("train", "val", "test")}
        log(f"  cached features: " + ", ".join(f"{s} {tuple(v['z'].shape)}" for s, v in feats.items()))
        hist = []

        rxs = {}
        for mode in ("b0", "shared"):
            f_rx = os.path.join(sd, f"rx_{mode}.pt")
            rx = OFDMReceiver(pipe, jmax).to(a.device)
            if os.path.exists(f_rx):
                rx.load_state_dict(torch.load(f_rx, map_location=a.device))
                rx.eval()
                log(f"  receiver {mode}: loaded")
            else:
                log(f"  receiver {mode}: training {a.rx_epochs} epochs")
                rx, h = train_receiver(pipe, feats["train"], feats["val"], cw, o, mode, seed, a.device, log)
                torch.save(rx.state_dict(), f_rx)
                hist += h
            for q in rx.parameters():
                q.requires_grad = False
            rxs[mode] = rx

        allocs = {}
        variants = [("joint", True)] + ([("twostep", False)] if a.two_step else [])
        for lam in a.lambdas:
            for name, use_csi in variants:
                tag = f"{name}_lam{lam:g}"
                f_al = os.path.join(sd, f"{tag}.pt")
                al = JointAllocator(feats["train"]["cls"].shape[1], 3, a.n_sub, use_csi=use_csi).to(a.device)
                if os.path.exists(f_al):
                    al.load_state_dict(torch.load(f_al, map_location=a.device))
                    al.eval()
                    log(f"  allocator {tag}: loaded")
                else:
                    log(f"  allocator {tag}: training {a.alloc_epochs} epochs")
                    al, h = train_allocator(rxs["shared"], feats["train"], feats["val"], cw, o, lam, use_csi,
                                            seed, a.device, log)
                    torch.save(al.state_dict(), f_al)
                    hist += h
                allocs[tag] = al

        df = evaluate_ofdm(feats["test"], rxs["shared"], rxs["b0"], allocs, o, seed, a.snrs, PRIORITIES, a.device)
        df.to_parquet(f_eval)
        if hist:
            pd.DataFrame(hist).to_csv(os.path.join(sd, "history.csv"), index=False, mode="a")
        with open(os.path.join(sd, "log.txt"), "a") as fh:
            fh.write("\n".join(log_lines) + "\n")
        frames.append(df)
        del pipe, feats
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    df = pd.concat(frames, ignore_index=True)
    summ = summarize_ofdm(df)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    for prio in df.prio.unique():
        per_snr(df, "acc_mean", prio).to_csv(os.path.join(out, f"per_snr_acc_{prio.replace('/', '-')}.csv"))
        per_snr(df, "acc_weighted", prio).to_csv(os.path.join(out, f"per_snr_wacc_{prio.replace('/', '-')}.csv"))
        per_snr(df, "symbols", prio).to_csv(os.path.join(out, f"per_snr_symbols_{prio.replace('/', '-')}.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        cols = ["prio", "method", "symbols", "acc_mean", "d_acc_mean", "lo_acc_mean", "hi_acc_mean",
                "acc_weighted", "d_acc_weighted", "lo_acc_weighted", "hi_acc_weighted", "d_symbols"]
        print("\nAll SNRs and seeds. d_* = method minus B0 (paired, 95% CI over sentences):")
        print(summ[[c for c in cols if c in summ]].round(3).to_string(index=False))
        print("\nMean accuracy (%) per SNR, equal priority:")
        print(per_snr(df).to_string())
        print("\nSymbols per SNR, equal priority:")
        print(per_snr(df, "symbols").to_string())
    if a.smoke:
        print("\nSMOKE OK: receivers, allocators and evaluation ran (numbers are meaningless)")


if __name__ == "__main__":
    main()
