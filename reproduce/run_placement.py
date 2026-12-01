"""
reproduce/run_placement.py
──────────────────────────
Sub-channel study, step 1 (journal extension): which channel uses carry which task
token. No training: the stage-1 pipeline and the stage-2 allocator of an existing run
are loaded and evaluated on a block-fading (or frequency-selective) channel with
S sub-channels of 4 symbols, under every placement rule of tokenalloc/placement.py.

    python -m reproduce.run_placement --run_dir <alloc run, e.g. .../runs_rayleigh/cap16_lam0.005_v2>
           [--grid block|tdl] [--n_sub 16] [--seeds 0 1 2] [--out <folder>]
    python -m reproduce.run_placement --smoke      (tiny random model on CPU, checks the code path)

The allocator run folder must contain config.json and seed{n}/allocator.pt; the pipeline
is read from <run_dir>/../pipeline/seed{n}/model.pt unless --pipeline is given.
Finished seeds are skipped (Colab disconnects).
"""

import argparse
import json
import os
import tempfile

import pandas as pd
import torch

from common.data import make_loaders
from common.utils import load_encoder, set_seed
from tokenalloc.placement import RULES, add_rule_oracle, evaluate_placement, per_snr, summarize


def build(cfg, seed, device, pipeline_path=None, allocator_path=None):
    from tokenalloc.model import TokenAllocSystem
    bert, tok = load_encoder(cfg["encoder"])
    _, _, loaders = make_loaders(cfg["data"], tok, cfg["train"].get("batch_size", 16), seed)
    model = TokenAllocSystem(bert, cfg.get("allocator", {}), cfg.get("tokens_per_task", 4),
                             cfg.get("max_tokens_per_task")).to(device)
    if pipeline_path:
        state = {k: v for k, v in torch.load(pipeline_path, map_location=device).items()
                 if not k.startswith("allocator.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert all(k.startswith("allocator.") for k in missing) and not unexpected, (missing, unexpected)
    if allocator_path:
        model.allocator.load_state_dict(torch.load(allocator_path, map_location=device))
    return model.eval(), loaders


def smoke_config(tmp):
    from common.tiny import synthetic_parquet
    from reproduce.runner import Study
    st = Study(out_root=tmp, seeds=[0], tokens_per_task=4, caps=(6,), main_cap=6, smoke=True,
               channel="Rayleigh", snrs=(-5, 10))
    cfg = st._alloc(6, 0.005)
    synthetic_parquet(cfg["data"]["path"], n=cfg["data"].get("n", 96))
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir")
    p.add_argument("--pipeline", help="pattern with {seed}; default <run_dir>/../pipeline/seed{seed}/model.pt")
    p.add_argument("--grid", default="block", choices=["block", "tdl"])
    p.add_argument("--n_sub", type=int, default=16)
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--snrs", type=float, nargs="*")
    p.add_argument("--rules", nargs="*", default=list(RULES))
    p.add_argument("--out")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if a.smoke:
        tmp = tempfile.mkdtemp(prefix="placement_smoke_")
        cfg, seeds, out = smoke_config(tmp), [0], a.out or os.path.join(tmp, "out")
        paths = lambda s: (None, None)                                    # random weights
    else:
        with open(os.path.join(a.run_dir, "config.json")) as f:
            cfg = json.load(f)
        seeds = a.seeds or cfg["seeds"]
        out = a.out or os.path.join(a.run_dir, f"placement_{a.grid}{a.n_sub}")
        pipe = a.pipeline or os.path.join(os.path.dirname(os.path.normpath(a.run_dir)), "pipeline",
                                          "seed{seed}", "model.pt")
        paths = lambda s: (pipe.format(seed=s), os.path.join(a.run_dir, f"seed{s}", "allocator.pt"))
    os.makedirs(out, exist_ok=True)
    print(f"== placement study  grid={a.grid}  sub-channels={a.n_sub}  cap={cfg['cap']}  seeds={seeds}  "
          f"device={a.device}  out={out}")

    frames = []
    for seed in seeds:
        f = os.path.join(out, f"seed{seed}.parquet")
        if os.path.exists(f):
            print(f"seed {seed}: done, loading {f}")
            frames.append(pd.read_parquet(f))
            continue
        set_seed(seed)
        pipe_path, alloc_path = paths(seed)
        model, loaders = build(cfg, seed, a.device, pipe_path, alloc_path)
        print(f"seed {seed}: pipeline {pipe_path}, allocator {alloc_path}")
        df = evaluate_placement(model, loaders["test"], cfg, seed, a.device, grid_model=a.grid,
                                n_sub=a.n_sub, rules=a.rules, snrs=a.snrs)
        df.to_parquet(f)
        frames.append(df)
    df = add_rule_oracle(pd.concat(frames, ignore_index=True))
    summ = summarize(df)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    tab = per_snr(df)
    tab.to_csv(os.path.join(out, "per_snr.csv"))
    sym = df.pivot_table(index="snr_db", columns="counts", values="symbols", aggfunc="mean").round(1)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\nMean accuracy (%), symbols, and difference from the random rule (points, 95% CI):")
        print(summ.round(3).to_string(index=False))
        print("\nMean accuracy (%) per SNR:")
        print(tab.to_string())
        print("\nSymbols per SNR:")
        print(sym.to_string())
    if a.smoke:
        print("\nSMOKE OK: shapes and every rule ran (numbers are meaningless)")


if __name__ == "__main__":
    main()
