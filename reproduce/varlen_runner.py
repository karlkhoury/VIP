"""
reproduce/varlen_runner.py
──────────────────────────
Configs and runs of the variable-length study (Methods A and B), for the notebooks
extended_allocator.ipynb and predictor_greedy.ipynb. Built on reproduce/runner.py: same
results folder as the paper notebook (so the paper's stage-1 pipeline and published
allocators are found there), same seeds, SNRs, noise seed, resumable runs.

Problem: minimize E[ sum_t w_t CE_t(k_t, l_t) + lambda * sum_t k_t l_t ]
         s.t. 1 <= k_t <= 8, l_t in {1, 2, 4, 8}, sum_t k_t l_t <= N_max.
N_max = 64 symbols (the paper's cap of 16 tokens x 4 symbols); lambda per SYMBOL
(the paper's 0.005 per token = 0.00125 per symbol).

Runs (all in out_root):
  varlen_pipeline           shared stage 1 (whichever notebook runs first trains it)
  varlen_icc_lam<l>         ICC allocator (k only, l = 4) retrained on the new pipeline
  varlen_ext_lam<l>         Method A, one run per price
  varlen_oracle             greedy / exact on the measured losses (no training), all prices
  varlen_pred               Method B: predictors + every decision rule, all prices
  varlen_fold<f>, varlen_pred_cf   Fix 3 cross-fitting (only if needed)
  phase0                    Method B feasibility on the paper pipeline
"""

import os

from common.utils import deep_update
from reproduce.runner import EQUAL_W, SNRS, Study

PAPER_LAMBDA_PER_TOKEN = 0.005


class VarLenStudy(Study):
    ENTRY = "reproduce.run_varlen"
    KEEP = Study.KEEP + ("[varlen", "[ext", "[icc", "[pred", "variance split", "Fix 3", "warm start",
                         "fold ", "paper allocator", "loaded allocator", "pipeline from")

    def __init__(self, out_root="runs/paper", seeds=(0, 1, 2), channel="AWGN", smoke=False,
                 tokens_per_task=32, n_max=64, lam=PAPER_LAMBDA_PER_TOKEN / 4,
                 lambda_grid=(0.00025, 0.0005, 0.00075, 0.00125, 0.0025, 0.005),
                 paper_tag="_v2", alloc_epochs=80, val_draws=5, stage1_epochs=6, pred_epochs=30,
                 snrs=SNRS, priority_snrs=(-10, -5, 0),
                 priority_grid=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
                 n_folds=5, fold_epochs=18, data_path="data/phrasebank_multitask.parquet"):
        super().__init__(out_root=out_root, seeds=seeds, tokens_per_task=tokens_per_task, caps=(n_max // 4,),
                         main_cap=n_max // 4, lambda_grid=[4 * l for l in lambda_grid], snrs=snrs,
                         priority_snrs=priority_snrs, priority_grid=priority_grid, ablation=(),
                         data_path=data_path, smoke=smoke, channel=channel, tag=paper_tag,
                         alloc_epochs=alloc_epochs, val_draws=val_draws)
        self.n_max = n_max
        self.lam = float(lam)                                # main price per symbol
        self.sym_grid = [float(l) for l in lambda_grid]      # prices per symbol
        self.stage1_epochs, self.pred_epochs = stage1_epochs, pred_epochs
        self.n_folds, self.fold_epochs = n_folds, fold_epochs

    # ── names ────────────────────────────────────────────────────────────────
    VARLEN = "varlen_pipeline"
    PRED = "varlen_pred"
    PRED_CF = "varlen_pred_cf"
    ORACLE = "varlen_oracle"
    PHASE0 = "phase0"

    def icc_name(self, lam):
        return f"varlen_icc_lam{lam:g}"

    def ext_name(self, lam):
        return f"varlen_ext_lam{lam:g}"

    def fold_name(self, f):
        return f"varlen_fold{f}"

    # the paper's published runs (made by paper_results.ipynb in the same folder)
    @property
    def paper_lambda(self):
        return 4 * self.lam

    def published_name(self, lam_per_token=None):
        return self.alloc_name(self.main_cap, self.paper_lambda if lam_per_token is None else lam_per_token)

    def published_priority_name(self):
        return self.priority_name("gain", self.paper_lambda)

    def _ckpt(self, name, file="model.pt"):
        return os.path.join(self.run_dir(name), "seed{seed}", file)

    # ── configs ──────────────────────────────────────────────────────────────
    def _sweep(self):
        return [[round((1 - w) / 2, 4), round((1 - w) / 2, 4), w] for w in self.priority_grid]

    def _vbase(self, task, blocks, lam=None, **extra):
        cfg = deep_update(self._base(), {
            "cap": self.main_cap, "max_tokens_per_task": min(8, self.J), "save_checkpoint": True,
            "init_checkpoint": self._ckpt(self.PIPELINE),
            "varlen_checkpoint": self._ckpt(self.VARLEN),
            "varlen": {"task": task, "n_max": self.n_max, "lambda": float(self.lam if lam is None else lam),
                       "stage1_epochs": 1 if self.smoke else self.stage1_epochs, "hinge": 0.01,
                       "levels": [0, 1, 2, 3], "n_folds": self.n_folds},
            "train": {"allocator_stage": "frozen", "epochs_allocator": 2 if self.smoke else self.alloc_epochs,
                      "lr_allocator": 1.0e-3, "val_draws": self.val_draws},
            "eval": {"blocks": blocks, "splits": ["test"]},
        })
        return deep_update(cfg, extra)

    def _main(self, methods):
        return {"snrs": list(self.snrs), "priorities": [EQUAL_W], "methods": list(methods)}

    def _prio(self, methods):
        return {"snrs": list(self.priority_snrs), "priorities": self._sweep(), "methods": list(methods)}

    def varlen_pipeline_config(self):
        cfg = self._vbase("pipeline", [self._main(["equal", "grid"])])
        return self._write(self.VARLEN, cfg)

    def fold_config(self, f):
        cfg = self._vbase("fold_pipeline", [self._main(["equal"])])
        cfg["varlen"].update({"fold": f, "stage1_epochs": 1 if self.smoke else self.fold_epochs})
        return self._write(self.fold_name(f), cfg)

    def icc_config(self, lam=None):
        lam = self.lam if lam is None else lam
        blocks = [self._main(["equal", "icc"])]
        if lam == self.lam:
            blocks.append(self._prio(["equal", "icc"]))
        cfg = self._vbase("stage2", blocks, lam, varlen={"mode": "icc"})
        return self._write(self.icc_name(lam), cfg)

    def ext_config(self, lam=None):
        lam = self.lam if lam is None else lam
        blocks = [self._main(["equal", "ext"])]
        if lam == self.lam:
            blocks.append(self._prio(["equal", "ext"]))
        cfg = self._vbase("stage2", blocks, lam, varlen={"mode": "ext"})
        return self._write(self.ext_name(lam), cfg)

    def oracle_config(self):
        """Greedy and exact decisions on each test sentence's MEASURED losses (shared by both notebooks)."""
        lam = f"{self.lam:g}"
        main = ["equal"] + [f"oracle_greedy@{l:g}" for l in self.sym_grid] + [f"oracle_exact@{lam}"]
        cfg = self._vbase("oracle", [self._main(main), self._prio(["equal", f"oracle_greedy@{lam}"])])
        return self._write(self.ORACLE, cfg)

    def _pred_cfg(self, task, variants, crossfit=False):
        lam = f"{self.lam:g}"
        main = ["equal"] + [f"pred_greedy@{l:g}" for l in self.sym_grid] + [f"pred_exact@{lam}"]
        main += [f"pred_{v}_greedy@{lam}" for v in variants]
        if crossfit:
            main += [f"pred_crossfit_greedy@{lam}", f"pred_crossfit_exact@{lam}"]
        prio = ["equal", f"pred_greedy@{lam}"]
        return self._vbase(task, [self._main(main), self._prio(prio)], predictor={
            "levels": [0, 1, 2, 3], "epochs": 2 if self.smoke else self.pred_epochs, "batch_size": 64,
            "lr": 1.0e-3, "width": 128, "val_draws": 1 if self.smoke else 3, "variants": list(variants)})

    def pred_config(self, variants=("snr_only", "tailsum", "valfit")):
        return self._write(self.PRED, self._pred_cfg("predictor", variants))

    def pred_crossfit_config(self, variants=()):
        cfg = self._pred_cfg("predictor", variants, crossfit=True)
        cfg["fold_checkpoints"] = [self._ckpt(self.fold_name(f)) for f in range(self.n_folds)]
        return self._write(self.PRED_CF, cfg)

    def phase0_config(self, widths=(32, 64, 128, 256)):
        lam = f"{self.lam:g}"
        main = ["equal", "icc_published", f"oracle_greedy@{lam}", f"oracle_exact@{lam}",
                f"pred_h128_exact@{lam}", f"pred_snr_only_greedy@{lam}"]
        main += [f"pred_h{w}_greedy@{lam}" for w in widths]
        cfg = self._vbase("phase0", [self._main(main)], predictor={
            "levels": [2], "epochs": 2 if self.smoke else self.pred_epochs, "batch_size": 64, "lr": 1.0e-3,
            "widths": list(widths), "val_draws": 1 if self.smoke else 3, "variance_draws": 2 if self.smoke else 4})
        cfg["varlen"]["levels"] = [2]
        cfg["icc_allocator"] = self._ckpt(self.published_name(), "allocator.pt")
        cfg["eval"]["variance_snrs"] = [-10, 0, 10] if self.smoke else [-10, -5, 0, 5, 10]
        return self._write(self.PHASE0, cfg)

    # ── the paper's own runs (prerequisites; skipped when already done) ──────
    def paper_study(self):
        """The paper Study with the settings of paper_results.ipynb (same names, same configs)."""
        kw = dict(out_root=self.out_root, channel=self.channel, seeds=self.seeds, tokens_per_task=self.J,
                  caps=(self.main_cap,), main_cap=self.main_cap, snrs=self.snrs,
                  priority_snrs=self.priority_snrs, priority_grid=self.priority_grid,
                  smoke=self.smoke, tag=self.tag, alloc_epochs=self.alloc_epochs, val_draws=self.val_draws)
        if self.smoke:
            kw["lambda_grid"] = (self.paper_lambda,)
        return Study(**kw)

    def missing_paper_runs(self):
        """Paper results this study reads; returns the ones not found in out_root."""
        need = [self.PIPELINE, self.published_name(), self.published_priority_name()]
        return [n for n in need if len(self.done_seeds(n)) < len(self.seeds)]
