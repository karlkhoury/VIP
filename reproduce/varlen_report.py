"""
reproduce/varlen_report.py
──────────────────────────
Tables, figures and paired-bootstrap tests of the variable-length study, built on
reproduce/report.py (same loading, same pairing on (seed, SNR, priority, sentence),
same sentence-cluster bootstrap with 10,000 resamples).

"Better" (CLAUDE.md §7), made operational on two paired CIs (accuracy, symbols):
  better  = accuracy significantly higher and symbols not significantly higher,
            or symbols significantly lower and accuracy not significantly lower;
  worse   = the mirror image; otherwise "no significant difference" or "trade-off".
"""

import glob
import json
import os

import numpy as np
import pandas as pd

from reproduce.report import KEY, Report, ci, md, plt, table

C = {"equal": "#2b2b2b", "equal_paper": "#9a9a9a", "icc_published": "#2a78d6", "icc": "#7fb2e8",
     "ext": "#eb6834", "pred": "#1baf7a", "oracle": "#8a5cc2"}
N_BOOT = 10_000


def cluster_bootstrap(a, b, clusters, n_resamples=N_BOOT, alpha=0.05, seed=0):
    """
    Paired bootstrap of mean(a - b) that resamples whole sentences (clusters) with replacement,
    keeping every seed and SNR of a sentence together (its cases are correlated). Self-contained,
    so this study does not depend on the version of common/stats.py.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    g = pd.DataFrame({"c": np.asarray(clusters), "d": d}).groupby("c").d.agg(["sum", "count"])
    S, C = g["sum"].values, g["count"].values.astype(np.float64)
    w = np.random.default_rng(seed).multinomial(len(S), np.full(len(S), 1.0 / len(S)), size=n_resamples)
    lo, hi = np.quantile((w @ S) / (w @ C), [alpha / 2, 1 - alpha / 2])
    return {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "significant": bool(lo > 0 or hi < 0), "n_units": int(len(d)), "n_clusters": int(len(S))}


def verdict(dacc, dsym):
    acc_up, acc_dn = dacc["lo"] > 0, dacc["hi"] < 0
    sym_up, sym_dn = dsym["lo"] > 0, dsym["hi"] < 0
    if acc_up and not sym_up:
        return "better (higher accuracy)" + ("" if not sym_dn else ", fewer symbols")
    if sym_dn and not acc_dn:
        return "better (fewer symbols, accuracy difference not significant)"
    if acc_dn and not sym_dn:
        return "worse (lower accuracy)"
    if sym_up and not acc_up:
        return "worse (more symbols, accuracy difference not significant)"
    if not (acc_up or acc_dn or sym_up or sym_dn):
        return "no significant difference"
    return "trade-off"


class VarLenReport(Report):
    def __init__(self, study):
        super().__init__(study, prefix="varlen_")
        self.s = study
        self.crossfit_needed = None

    @staticmethod
    def paired(a, b, metric, n=N_BOOT):
        m = a[KEY + [metric]].merge(b[KEY + [metric]], on=KEY, suffixes=("_a", "_b"))
        return cluster_bootstrap(m[f"{metric}_a"].values, m[f"{metric}_b"].values, m["sentence_id"].values, n)

    # ── loading ──────────────────────────────────────────────────────────────
    def has(self, name):
        return bool(glob.glob(os.path.join(self.s.run_dir(name), "seed*", "per_sentence.csv.gz")))

    def get(self, name, rename=None, methods=None):
        d = self.load(name)
        d = d[d.seed.isin(self.s.seeds)]
        if rename:
            d["method"] = d["method"].replace(rename)
        if methods is not None:
            d = d[d.method.isin(methods)]
        for t in "SFE":
            if f"l_{t}" not in d:
                d[f"l_{t}"] = 4
            d[f"sym_{t}"] = d[f"k_{t}"] * d[f"l_{t}"]
        if "symbols_header" not in d:      # paper runs: 9 header bits (QPSK, 5 symbols) except the fixed split
            d["symbols_header"] = d["symbols"] + np.where(d.method.str.startswith("equal"), 0, 5)
        return d

    def published(self):
        return self.get(self.s.published_name(), {"allocator": "icc_published", "equal": "equal_paper"},
                        ["icc_published", "equal_paper"])

    def eq_main(self, d):
        return d[(d.w_S == 0.33) & (d.w_F == 0.33)]

    def compare(self, a, b, label_a, label_b):
        dacc = self.paired(a, b, "acc", N_BOOT)
        dsym = self.paired(a, b, "symbols", N_BOOT)
        return {"method": label_a, "vs": label_b, "Δ accuracy (points) [95% CI]": ci(dacc),
                "Δ symbols [95% CI]": ci(dsym, 1), "verdict": verdict(dacc, dsym)}

    # ── stage 1 ──────────────────────────────────────────────────────────────
    def stage1(self):
        d = self.get(self.s.VARLEN)
        g = d[d.method.str.startswith("grid_")].copy()
        g["k"] = g.method.str.extract(r"_k(\d+)_").astype(int)
        g["l"] = g.method.str.extract(r"_l(\d+)$").astype(int)
        md("**New stage-1 pipeline: accuracy with k tokens per task of l symbols each (no allocator, test)**")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, snr in zip(axes, (-5, 5) if self.s.smoke else (-10, 5)):
            sub = g[g.snr_db == snr].groupby(["l", "k"]).acc.mean().reset_index()
            for l, s in sub.groupby("l"):
                ax.plot(3 * s.k * l, s.acc, "o-", ms=3, label=f"l = {l}")
            ax.set_xscale("log", base=2)
            ax.set_title(f"{snr} dB")
            ax.set_xlabel("symbols per sentence")
            ax.set_ylabel("mean accuracy (%)")
        axes[0].legend(fontsize=8)
        self.save(fig, "stage1_grid")
        rows = []
        if self.has(self.s.published_name()):
            p = self.eq_main(self.published())
            e = self.eq_main(d[d.method == "equal"])
            rows.append({"pipeline": "paper (4 symbols per token)", "equal split accuracy": p[p.method == "equal_paper"].acc.mean()})
            rows.append({"pipeline": "new (variable length, warm-started)", "equal split accuracy": e.acc.mean()})
            table(pd.DataFrame(rows), "Equal split 6/5/5 tokens x 4 symbols (64 symbols): paper vs new pipeline")

    # ── Phase 0 ──────────────────────────────────────────────────────────────
    def phase0(self):
        js = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(self.s.run_dir(self.s.PHASE0), "seed*", "phase0.json")))]
        if not js:
            md("Phase 0 has not run yet.")
            return
        vs = pd.DataFrame([{"seed": j["seed"], "SNR": j["variance_split"]["snr_share"],
                            "sentence": j["variance_split"]["sentence_share"],
                            "channel draw": j["variance_split"]["draw_share"]} for j in js])
        table(vs, "Phase 0: share of the variance of the measured loss explained by each source (validation)")
        rows = []
        for j in js:
            for k, v in j["predictors"].items():
                if isinstance(v, dict):
                    rows.append({"seed": j["seed"], "predictor": k, "val MSE": v["val_mse"], "val regret": v["val_regret"]})
            rows.append({"seed": j["seed"], "predictor": "no input (mean grid)", "val MSE": j["predictors"]["no_input_mse"],
                         "val regret": np.nan})
        t = pd.DataFrame(rows).groupby("predictor", sort=False)[["val MSE", "val regret"]].mean().reset_index()
        table(t, "Phase 0: predictor width (validation MSE of the 24 losses; regret of greedy on predicted vs measured)", 4)
        d = self.eq_main(self.get(self.s.PHASE0))
        eq = d[d.method == "equal"]
        rows = []
        for m, s in d.groupby("method", sort=False):
            r = {"method": m, "symbols": s.symbols.mean(), "accuracy (%)": s.acc.mean()}
            if m != "equal":
                r.update(self.compare(s, eq, m, "equal"))
            rows.append(r)
        table(pd.DataFrame(rows), "Phase 0 (test, paper pipeline, l = 4): decisions at the paper's price")
        if self.has(self.s.published_name()):
            pub = self.eq_main(self.published())
            for mine, theirs in (("equal", "equal_paper"), ("icc_published", "icc_published")):
                a, b = d[d.method == mine], pub[pub.method == theirs]
                m = a[KEY + ["acc", "symbols"]].merge(b[KEY + ["acc", "symbols"]], on=KEY)
                if len(m):
                    md(f"Reproduction check `{mine}` vs the published run: {len(m):,} paired cases, "
                       f"max |Δ accuracy| = {np.abs(m.acc_x - m.acc_y).max():.3g}, "
                       f"max |Δ symbols| = {np.abs(m.symbols_x - m.symbols_y).max():.3g} (0 = identical).")

    # ── method-specific diagnostics ──────────────────────────────────────────
    def method_a(self):
        d = self.get(self.s.ext_name(self.s.lam))
        e = self.eq_main(d[d.method == "ext"])
        rep = e.groupby("snr_db").repaired.mean().mul(100) if "repaired" in e else None
        md(f"**Method A at λ = {self.s.lam:g} per symbol**: cap repair triggered for "
           f"{100 * e.repaired.mean():.2f}% of the test cases (per SNR: "
           + ", ".join(f"{s:g} dB {v:.1f}%" for s, v in rep.items()) + ").")
        h = e.melt(id_vars=["snr_db"], value_vars=["l_S", "l_F", "l_E"], var_name="task", value_name="l")
        tab = h.groupby(["snr_db", "l"]).size().unstack(fill_value=0)
        tab = (tab.T / tab.sum(1)).T.mul(100).reset_index()
        tab.columns = [str(c) if c == "snr_db" else f"l = {c} (%)" for c in tab.columns]
        table(tab, "Method A: symbols per token chosen (all tasks), per SNR", 1)
        self.fix4("ext", self.s.ext_name(self.s.lam), "ext")

    def method_b(self, ablations_only=False):
        """ablations_only: just the ablation table (after cross-fitting adds its row)."""
        d = self.eq_main(self.get(self.s.PRED))
        lam = f"{self.s.lam:g}"
        if not ablations_only:
            self._fix2(d)
            self.fix3()
        self._ablations(d, lam)
        if not ablations_only:
            self.fix4("pred", self.s.PRED, f"pred_greedy@{lam}")

    def _fix2(self, d):
        dor = self.eq_main(self.get(self.s.ORACLE)) if self.has(self.s.ORACLE) else d.iloc[:0]
        lam = f"{self.s.lam:g}"
        rows = []
        for src, dd in (("pred", d), ("oracle", dor)):
            g, x = dd[dd.method == f"{src}_greedy@{lam}"], dd[dd.method == f"{src}_exact@{lam}"]
            if not (len(g) and len(x)):
                continue
            m = g[KEY + ["cew_S", "cew_F", "cew_E", "symbols", "acc"]].merge(
                x[KEY + ["cew_S", "cew_F", "cew_E", "symbols", "acc"]], on=KEY, suffixes=("_g", "_x"))
            obj = lambda s: m[[f"cew_S{s}", f"cew_F{s}", f"cew_E{s}"]].mean(1) + self.s.lam * m[f"symbols{s}"]
            gap = obj("_g") - obj("_x")
            rows.append({"losses": "predicted" if src == "pred" else "measured (oracle)",
                         "objective gap greedy − exact (mean)": gap.mean(),
                         "share of cases with a gap > 0 (%)": 100 * (gap > 1e-9).mean(),
                         "unused budget, greedy (symbols)": self.s.n_max - m.symbols_g.mean(),
                         "unused budget, exact (symbols)": self.s.n_max - m.symbols_x.mean(),
                         "accuracy greedy − exact (points)": (m.acc_g - m.acc_x).mean()})
        table(pd.DataFrame(rows), f"Method B, Fix 2: greedy vs exact at λ = {lam} per symbol (objective on the realized "
                                  "test losses; for the oracle these are the losses it optimized)", 4)

    def _ablations(self, d, lam):
        abl = []
        base = d[d.method == f"pred_greedy@{lam}"]
        for v in ("snr_only", "tailsum", "valfit", "crossfit"):
            for name, src in ((f"pred_{v}_greedy@{lam}", self.s.PRED), (f"pred_{v}_greedy@{lam}", self.s.PRED_CF)):
                s = d[d.method == name] if src == self.s.PRED else (
                    self.eq_main(self.get(src))[lambda x: x.method == name] if self.has(src) else d.iloc[:0])
                if len(s):
                    abl.append({"predictor": v, "symbols": s.symbols.mean(), "accuracy (%)": s.acc.mean(),
                                **self.compare(s, base, v, "main predictor (CLS + SNR, free form)")})
                    break
        if abl:
            table(pd.DataFrame(abl), "Method B ablations (Fix 1 tail-sum, Fix 5 SNR-only), against the main predictor")

    def fix3(self):
        js = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(self.s.run_dir(self.s.PRED), "seed*", "fix3.json")))]
        if not js:
            return
        rows = []
        li = js[0]["levels"].index(2) if 2 in js[0]["levels"] else 0
        for j in js:
            for snr in j["train"]:
                for i, t in enumerate(("sentiment", "fls", "esg")):
                    tr, va = np.array(j["train"][snr][i]), np.array(j["val"][snr][i])
                    rows.append({"SNR": float(snr), "task": t, "train loss (k=8, l=4)": tr[7][li],
                                 "val loss (k=8, l=4)": va[7][li],
                                 "val − train, mean over the grid": float((va - tr).mean())})
        t = pd.DataFrame(rows).groupby(["SNR", "task"]).mean().reset_index()
        table(t, "Fix 3: measured loss on training vs validation sentences (same pipeline, same noise seeds)", 3)
        d = self.eq_main(self.get(self.s.PRED))
        lam = f"{self.s.lam:g}"
        a, b = d[d.method == f"pred_greedy@{lam}"], d[d.method == f"pred_valfit_greedy@{lam}"]
        if not len(b):
            return
        m = a[KEY + ["k_S", "k_F", "k_E", "l_S", "l_F", "l_E"]].merge(
            b[KEY + ["k_S", "k_F", "k_E", "l_S", "l_F", "l_E"]], on=KEY)
        changed = (m[["k_S_x", "k_F_x", "k_E_x", "l_S_x", "l_F_x", "l_E_x"]].values !=
                   m[["k_S_y", "k_F_y", "k_E_y", "l_S_y", "l_F_y", "l_E_y"]].values).any(1).mean()
        a, b = (x.assign(objective=x[["cew_S", "cew_F", "cew_E"]].mean(1) + self.s.lam * x["symbols"]) for x in (a, b))
        dob = self.paired(b, a, "objective", N_BOOT)
        need = dob["hi"] < 0
        self.crossfit_needed = bool(need)
        md(f"**Fix 3 decision test.** A predictor fitted on validation losses (sentences stage 1 never trained on) "
           f"changes the decision for {100 * changed:.1f}% of the test cases. Its measured test objective minus the "
           f"main predictor's: {ci(dob, 4)}. "
           + ("The CI is below 0: the training-set losses are optimistic in a way that changes decisions, so "
              "**run the 5-fold cross-fitting** (next cell)." if need else
              "The CI does not lie below 0: the train/validation difference does not change decisions in a way that "
              "costs anything, so **cross-fitting is skipped**."))

    def fix4(self, label, run, method):
        """Count cases where a task gets FEWER symbols when its own priority rises (no guarantee is claimed)."""
        d = self.get(run)
        p = d[(d.method == method) & d.snr_db.isin(self.s.priority_snrs) & (d.w_S != 0.33)].copy()
        if p.w_E.nunique() < 2:
            return
        p = p.sort_values("w_E")
        rows = []
        for snr, s in p.groupby("snr_db"):
            piv = s.pivot_table(index=["seed", "sentence_id"], columns="w_E", values="sym_E")
            diff = np.diff(piv.values, axis=1)
            rows.append({"SNR": snr, "steps of w_E": diff.size,
                         "ESG gets fewer symbols (%)": 100 * (diff < 0).mean(),
                         "sentences with at least one decrease (%)": 100 * (diff < 0).any(1).mean()})
        table(pd.DataFrame(rows), f"Fix 4 ({label}): ESG priority raised step by step (0.1 to 0.9); "
                                  "how often ESG's symbols go DOWN", 2)

    # ── the comparison with the ICC paper ────────────────────────────────────
    def _rows_main(self, new):
        """Main-price rows of the comparison, each with its own equal split."""
        s, lam = self.s, f"{self.s.lam:g}"
        out = []
        v = self.eq_main(self.get(s.VARLEN)) if self.has(s.VARLEN) else None
        eq_new = v[v.method == "equal"] if v is not None else None
        if eq_new is not None:
            out.append(("equal split (new pipeline)", eq_new, None))
        if self.has(s.published_name()):
            pub = self.eq_main(self.published())
            out.append(("equal split (paper pipeline)", pub[pub.method == "equal_paper"], None))
            out.append(("ICC allocator as published", pub[pub.method == "icc_published"], pub[pub.method == "equal_paper"]))
        if self.has(s.icc_name(s.lam)):
            d = self.eq_main(self.get(s.icc_name(s.lam)))
            out.append(("ICC allocator retrained (new pipeline, l = 4)", d[d.method == "icc"], d[d.method == "equal"]))
        if self.has(s.ORACLE):
            d = self.eq_main(self.get(s.ORACLE))
            out.append(("greedy oracle (measured losses)", d[d.method == f"oracle_greedy@{lam}"], d[d.method == "equal"]))
        if self.has(s.PRED):
            d = self.eq_main(self.get(s.PRED))
            if new == "pred":
                out.append(("NEW: predictor + greedy (Method B)", d[d.method == f"pred_greedy@{lam}"], d[d.method == "equal"]))
                out.append(("predictor + exact (Method B)", d[d.method == f"pred_exact@{lam}"], d[d.method == "equal"]))
        if new == "ext" and self.has(s.ext_name(s.lam)):
            d = self.eq_main(self.get(s.ext_name(s.lam)))
            out.append(("NEW: extended allocator (Method A)", d[d.method == "ext"], d[d.method == "equal"]))
        return out

    def comparison(self, new):
        """new = 'ext' (Method A) or 'pred' (Method B)."""
        s = self.s
        md(f"## Comparison with the ICC paper ({s.channel}, N_max = {s.n_max} symbols, λ = {s.lam:g} per symbol)")
        rows, main = [], self._rows_main(new)
        for label, d, ref in main:
            r = {"row": label, "symbols / sentence": d.symbols.mean(), "payload + header": d.symbols_header.mean(),
                 "accuracy (%)": d.acc.mean()}
            if ref is not None and len(d) and len(ref):
                r.update({k: v for k, v in self.compare(d, ref, label, "equal").items() if k not in ("method", "vs")})
            rows.append(r)
        table(pd.DataFrame(rows), f"1. Test set, {len(s.seeds)} seed(s) x {len(s.snrs)} SNRs, equal priority. "
                                  "Δ against the equal split "
                                  "(64 symbols) of the SAME pipeline, paired bootstrap 95% CI (10,000 resamples)")
        md("Header assumption: sent with QPSK (2 bits per symbol) and error-free; 9 bits (k_t, 3 bits per task) "
           "for the ICC allocator, 15 bits (k_t and the level of l_t) when l_t is chosen, none for the fixed equal split.")
        lab = {r[0]: r[1] for r in main}
        newlab = [k for k in lab if k.startswith("NEW")]
        if newlab and "ICC allocator as published" in lab:
            r = self.compare(lab[newlab[0]], lab["ICC allocator as published"], newlab[0], "ICC allocator as published")
            table(pd.DataFrame([r]), "New method vs the published ICC allocator (same sentences, SNRs and first 4 "
                                     "symbols of noise)")
        self.curve(new)
        self.symbols_vs_snr(main)
        self.priority(new)

    def _curve_points(self, runs_methods):
        pts = []
        for run, method, lam in runs_methods:
            if not self.has(run):
                continue
            d = self.eq_main(self.get(run))
            d = d[d.method == method]
            if len(d):
                pts.append((lam, d.symbols.mean(), d.acc.mean()))
        return pd.DataFrame(pts, columns=["lambda", "symbols", "acc"])

    def curve(self, new):
        s = self.s
        fig, ax = plt.subplots(figsize=(6, 4))
        icc = self._curve_points([(s.published_name(l), "allocator", l / 4) for l in s.lambda_grid])
        curves = {"ICC allocator as published": (icc, C["icc_published"])}
        if self.has(s.ORACLE):
            curves["greedy oracle (measured)"] = (self._curve_points(
                [(s.ORACLE, f"oracle_greedy@{l:g}", l) for l in s.sym_grid]), C["oracle"])
        if new == "pred":
            curves["NEW: predictor + greedy"] = (self._curve_points([(s.PRED, f"pred_greedy@{l:g}", l)
                                                                     for l in s.sym_grid]), C["pred"])
        else:
            curves["NEW: extended allocator"] = (self._curve_points([(s.ext_name(l), "ext", l) for l in s.sym_grid]),
                                                 C["ext"])
        rows = []
        for label, (p, col) in curves.items():
            if len(p):
                p = p.sort_values("symbols")
                ax.plot(p.symbols, p.acc, "o-", color=col, label=label, ms=4)
                for _, r in p.iterrows():
                    rows.append({"curve": label, "λ per symbol": f"{r['lambda']:g}","symbols": r.symbols, "accuracy (%)": r.acc})
        for label, d, _ in self._rows_main(new):
            if label.startswith("equal"):
                ax.plot(d.symbols.mean(), d.acc.mean(), "s", color=C["equal" if "new" in label else "equal_paper"],
                        label=label)
        ax.set_xlabel("average symbols per sentence")
        ax.set_ylabel("mean accuracy (%)")
        ax.set_title("2. Accuracy vs symbols over λ (test, equal priority)")
        ax.legend(fontsize=7)
        self.save(fig, f"{new}_curve")
        if rows:
            r = pd.DataFrame(rows)
            table(r, "Points of the curves", 3)
            # matched symbols: the ICC curve interpolated at the new method's symbols (descriptive, no CI)
            ic = r[r.curve == "ICC allocator as published"].sort_values("symbols")
            nw = r[r.curve.str.startswith("NEW")]
            if len(ic) >= 2 and len(nw):
                nw = nw.assign(icc_at_same_symbols=np.interp(nw.symbols, ic.symbols, ic["accuracy (%)"],
                                                             left=np.nan, right=np.nan))
                nw["Δ vs ICC curve (points)"] = nw["accuracy (%)"] - nw.icc_at_same_symbols
                table(nw, "New method vs the ICC curve at the same average symbols (linear interpolation; "
                          "NaN = outside the ICC curve's range)", 3)

    def symbols_vs_snr(self, main):
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for label, d, _ in main:
            m = d.groupby("snr_db").symbols.mean()
            ax.plot(m.index, m.values, "o-", ms=3, label=label)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("symbols per sentence")
        ax.set_title("3. Symbols vs SNR (test, equal priority)")
        ax.legend(fontsize=7)
        self.save(fig, "symbols_vs_snr")

    def priority(self, new):
        s = self.s
        sets = []
        if self.has(s.published_priority_name()):
            sets.append(("ICC allocator as published", self.get(s.published_priority_name(), {"allocator": "x"}), "x"))
            sets.append(("equal split (paper pipeline)", self.get(s.published_priority_name(), {"equal": "x"}), "x"))
        if self.has(s.icc_name(s.lam)):
            sets.append(("ICC retrained (new pipeline)", self.get(s.icc_name(s.lam)), "icc"))
        lam = f"{s.lam:g}"
        if self.has(s.ORACLE):
            sets.append(("greedy oracle", self.get(s.ORACLE), f"oracle_greedy@{lam}"))
        if self.has(s.PRED):
            if new == "pred":
                sets.append(("NEW: predictor + greedy", self.get(s.PRED), f"pred_greedy@{lam}"))
        if new == "ext" and self.has(s.ext_name(s.lam)):
            sets.append(("NEW: extended allocator", self.get(s.ext_name(s.lam)), "ext"))
        snrs = list(s.priority_snrs)
        fig, axes = plt.subplots(2, len(snrs), figsize=(4 * len(snrs), 6), squeeze=False)
        rows = []
        for label, d, m in sets:
            d = d[(d.method == m) & d.snr_db.isin(snrs) & (d.w_S != 0.33)]
            for j, snr in enumerate(snrs):
                g = d[d.snr_db == snr].groupby("w_E")
                if not len(d[d.snr_db == snr]):
                    continue
                acc, sym = g.correct_E.mean() * 100, g.sym_E.mean()
                axes[0, j].plot(acc.index, acc.values, "o-", ms=3, label=label)
                axes[1, j].plot(sym.index, sym.values, "o-", ms=3, label=label)
                axes[0, j].set_title(f"{snr:g} dB")
                rows.append({"method": label, "SNR": snr, "ESG acc at w_E=0.1": acc.iloc[0],
                             "ESG acc at w_E=0.9": acc.iloc[-1], "ESG symbols at 0.1": sym.iloc[0],
                             "ESG symbols at 0.9": sym.iloc[-1]})
        axes[0, 0].set_ylabel("ESG accuracy (%)")
        axes[1, 0].set_ylabel("ESG symbols")
        for ax in axes[1]:
            ax.set_xlabel("ESG priority w_E")
        axes[0, -1].legend(fontsize=7)
        fig.suptitle("4. Priority steering (test)")
        self.save(fig, f"{new}_priority")
        if rows:
            table(pd.DataFrame(rows), "4. Priority steering: ESG priority from 0.1 to 0.9", 2)
