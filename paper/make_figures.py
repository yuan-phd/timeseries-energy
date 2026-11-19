"""Build every table and figure of the paper from the result files (aggregated metrics only).

    python paper/make_figures.py [--final results/final]

Outputs: paper/generated/*.tex (tables) and paper/figures/*.pdf (figures).
Reads only the result directory (default results/final/, steps 15 to 20; python -m
tsenergy.rebuild passes results/rebuild/, recomputed from the released predictions) and
MODELS.md; no data files."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser()
_ap.add_argument("--final", default=str(ROOT / "results" / "final"))
FINAL = Path(_ap.parse_args().final)
GEN = ROOT / "paper" / "generated"
FIG = ROOT / "paper" / "figures"
GEN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05

ML = pd.read_csv(FINAL / "metrics_long.csv")
MAIN = pd.read_csv(FINAL / "main_table.csv")
PD_T = pd.read_csv(FINAL / "paired_diffs_vs_xgb_all.csv")
SIG = pd.read_csv(FINAL / "step17" / "a3_significance_tuned_default_both.csv")
PD_D = pd.read_csv(FINAL / "step17" / "paired_vs_default.csv")
CON_S = pd.read_csv(FINAL / "step17" / "a2_contrasts_24h_strata.csv")
DID = pd.read_csv(FINAL / "step17" / "a6_did_exploratory.csv")
PS = pd.read_csv(FINAL / "step17" / "a5_price_stats.csv")
THR = pd.read_csv(FINAL / "step17" / "a5_threshold_points.csv")
CON_O = pd.read_csv(FINAL / "step18" / "contrasts_overall_1d_7d.csv")
PS_TR = pd.read_csv(FINAL / "step20" / "train_price_stats.csv")

NAME = {"timestral209m": "Timestral-209M", "timestral28m": "Timestral-28M", "chronos2": "Chronos-2",
        "timesfm25": "TimesFM 2.5", "xgb_tuned": "XGBoost tuned", "xgb_default": "XGBoost default",
        "climatology": "Climatology", "persistence": "Persistence",
        "seasonal_persistence": "Seasonal persistence"}
CFG = {"none": "\\texttt{none}", "past_only": "\\texttt{past\\_only}", "known_future": "\\texttt{known\\_future}",
       "all": "all features", "-": "--", "none_realtime": "\\texttt{none} (real time)",
       "all_realtime": "all features (real time)"}
TT_NONE = "\\texttt{none}"
PER = {"test_a": "2025", "test_b": "2026"}
CELLS = [("1h", "test_a"), ("1h", "test_b"), ("24h", "test_a"), ("24h", "test_b")]
CELL_LBL = {c: f"{c[0].replace('h', ' h')} {PER[c[1]]}" for c in CELLS}
FM8 = [("timestral209m", "none"), ("timestral209m", "past_only"), ("timestral209m", "known_future"),
       ("timestral28m", "none"), ("timestral28m", "known_future"),
       ("chronos2", "none"), ("chronos2", "past_only"), ("chronos2", "known_future")]
FM9 = FM8 + [("timesfm25", "none")]
BASE = [("climatology", "-"), ("persistence", "-"), ("seasonal_persistence", "-")]
XGB = [("xgb_tuned", "all"), ("xgb_default", "all")]
ROWS = BASE + XGB + FM9


def grey(s, model):
    return f"\\textcolor{{gray}}{{{s}}}" if model == "timesfm25" else s


def label(m, c):
    return f"{NAME[m]} & {CFG[c]}"


def metric(h, p, m, c, met, stratum="all", subset="all", block="1d", variant="standard"):
    r = ML[(ML.horizon == h) & (ML.period == p) & (ML.model == m) & (ML.config == c) & (ML.metric == met)
           & (ML.stratum == stratum) & (ML.subset == subset) & (ML.block == block) & (ML.variant == variant)]
    assert len(r) == 1, (h, p, m, c, met, stratum, subset, block, variant, len(r))
    return r.iloc[0]


def ci(r, f):
    return f"{f.format(r.estimate)} [{f.format(r.ci_lo)}, {f.format(r.ci_hi)}]"


def favourable(met, est):
    """Direction in which a configuration-minus-XGBoost difference favours the configuration."""
    return est > 0 if met in ("pr_auc", "prec_top5", "prec_top10") else est < 0


def fp(p):
    """p-value; 0 means no resample on the other side of zero: below the resolution 0.002
    of a two-sided bootstrap p-value with 1,000 resamples."""
    return "$<$0.002" if p == 0 else f"{p:.3f}"


def sigmark(h, p, m, c, met, block="1d", stratum="all"):
    """Holm p < 0.05 AND difference favourable to the configuration (unfavourable significant
    differences get no marker; they are reported in the text and the appendix tables)."""
    s = SIG[(SIG.horizon == h) & (SIG.period == p) & (SIG.model == m) & (SIG.config == c) & (SIG.metric == met)
            & (SIG.block == block) & (SIG.stratum == stratum)]
    if len(s) == 0:
        return ""
    s = s.iloc[0]
    t = bool(s.sig_tuned) and favourable(met, s.estimate_tuned)
    d = bool(s.sig_default) and favourable(met, s.estimate_default)
    if t and d:
        return "$^{\\mathrm{b}}$"
    if t:
        return "$^{\\mathrm{t}}$"
    if d:
        return "$^{\\mathrm{d}}$"
    return ""


def cell_info(h, p, stratum="all", subset="all", variant="standard"):
    r = metric(h, p, "climatology", "-", "pr_auc", stratum, subset, variant=variant) if variant == "standard" else \
        metric(h, p, "xgb_tuned", "all_realtime", "pr_auc", variant=variant)
    return int(r.n), int(r.n_spikes), r.base_rate


def cpu(h, p, m, c, variant="standard"):
    r = MAIN[(MAIN.horizon == h) & (MAIN.period == p) & (MAIN.model == m) & (MAIN.config == c)
             & (MAIN.variant == variant)]
    v = r.iloc[0].cpu_s_per_forecast
    if m in dict(BASE):
        return "$<$0.0001"
    return f"{v:.5f}" if v < 0.01 else f"{v:.2f}"


def write(name, s):
    (GEN / name).write_text(s)


# ------------------------------------------------------------------ Table 1: main results

def table_main(h):
    lines = ["\\begin{tabular}{ll llrr r}", "\\toprule",
             "Model & Config & PR-AUC [95\\% CI] & Brier [95\\% CI] & CRPS [95\\% CI] & Cov.\\ 80\\% & CPU s \\\\",
             "\\midrule"]
    for p in ("test_a", "test_b"):
        n, k, b = cell_info(h, p)
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{Test {PER[p]}: {n:,} origins, {k:,} spikes, "
                     f"base rate {b:.3f}}}}} \\\\")
        for m, c in ROWS:
            pr, br, cr = (metric(h, p, m, c, x) for x in ("pr_auc", "brier", "crps"))
            cov = metric(h, p, m, c, "cov_10_90").estimate
            cells = [ci(pr, "{:.3f}") + sigmark(h, p, m, c, "pr_auc"),
                     ci(br, "{:.4f}") + sigmark(h, p, m, c, "brier"),
                     ci(cr, "{:.2f}") + sigmark(h, p, m, c, "crps"),
                     f"{cov:.3f}", cpu(h, p, m, c)]
            row = [NAME[m], CFG[c]] + cells
            lines.append(" & ".join(grey(x, m) for x in row) + " \\\\")
            if (m, c) in (("seasonal_persistence", "-"), ("xgb_default", "all")):
                lines.append("\\addlinespace[2pt]")
        if p == "test_a":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"tab_main_{h}.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ Table 2: 24 h strata

def table_strata():
    cols = [(p, s) for p in ("test_a", "test_b") for s in ("published", "not_published")]
    sl = {"published": "publ.", "not_published": "not publ."}
    lines = ["\\begin{tabular}{ll " + "rr" * 4 + "}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{PER[p]} {sl[s]}}}" for p, s in cols) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(4)),
             " & & " + " & ".join(["PR-AUC & CRPS"] * 4) + " \\\\", "\\midrule"]
    info = [cell_info("24h", p, s) for p, s in cols]
    lines.append("\\multicolumn{2}{l}{Origins / spikes} & " +
                 " & ".join(f"\\multicolumn{{2}}{{c}}{{{n:,} / {k:,}}}" for n, k, _ in info) + " \\\\")
    lines.append("\\multicolumn{2}{l}{Base rate} & " +
                 " & ".join(f"\\multicolumn{{2}}{{c}}{{{b:.3f}}}" for _, _, b in info) + " \\\\")
    lines.append("\\midrule")
    for m, c in BASE[:1] + XGB + FM9:
        vals = []
        for p, s in cols:
            vals.append(f"{metric('24h', p, m, c, 'pr_auc', s).estimate:.3f}" + sigmark("24h", p, m, c, "pr_auc", stratum=s))
            vals.append(f"{metric('24h', p, m, c, 'crps', s).estimate:.2f}" + sigmark("24h", p, m, c, "crps", stratum=s))
        lines.append(" & ".join(grey(x, m) for x in [NAME[m], CFG[c]] + vals) + " \\\\")
        if (m, c) == ("xgb_default", "all"):
            lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_strata.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ Table 3: covariate contrasts

CONTR = [("timestral209m", "past_only"), ("timestral209m", "known_future"), ("timestral28m", "known_future"),
         ("chronos2", "past_only"), ("chronos2", "known_future")]
CMET = [("crps", "CRPS", "{:+.2f}"), ("brier", "Brier", "{:+.4f}"), ("pr_auc", "PR-AUC", "{:+.3f}")]


def cmark(p1, p7):
    """Raw-p markers in a fixed-width slot so that they never touch the next column."""
    s = ""
    if p1 < ALPHA:
        s += "*"
    if p7 < ALPHA:
        s += "\\dag"
    return f"\\makebox[1.1em][l]{{$^{{{s}}}$}}"


def num(x):
    """Signed number in math mode (proper minus sign)."""
    return f"${x}$"


def table_contrasts():
    lines = ["\\begin{tabular}{lll rrrr}", "\\toprule",
             "\\multicolumn{7}{l}{\\textit{(a) All origins}} \\\\",
             "Model & Contrast & Metric & " + " & ".join(CELL_LBL[c] for c in CELLS) + " \\\\", "\\midrule"]
    for m, c in CONTR:
        for i, (met, ml, f) in enumerate(CMET):
            vals = []
            for h, p in CELLS:
                r = CON_O[(CON_O.horizon == h) & (CON_O.period == p) & (CON_O.model == m) & (CON_O.config == c)
                          & (CON_O.metric == met)].iloc[0]
                vals.append(num(f.format(r.estimate_1d)) + cmark(r.p_boot_1d, r.p_boot_7d))
            first = [NAME[m], CFG[c] + " $-$ " + TT_NONE] if i == 0 else ["", ""]
            lines.append(" & ".join(first + [ml] + vals) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\midrule",
              "\\multicolumn{7}{l}{\\textit{(b) 24 h by stratum, \\texttt{known\\_future} $-$ \\texttt{none}}} \\\\",
              "Model & & Metric & 2025 publ. & 2025 not publ. & 2026 publ. & 2026 not publ. \\\\", "\\midrule"]
    for m in ("timestral209m", "timestral28m", "chronos2"):
        for i, (met, ml, f) in enumerate(CMET):
            vals = []
            for p in ("test_a", "test_b"):
                for s in ("published", "not_published"):
                    g = CON_S[(CON_S.period == p) & (CON_S.stratum == s) & (CON_S.model == m)
                              & (CON_S.config == "known_future") & (CON_S.metric == met)]
                    r1, r7 = g[g.block == "1d"].iloc[0], g[g.block == "7d"].iloc[0]
                    vals.append(num(f.format(r1.estimate)) + cmark(r1.p_boot, r7.p_boot))
            first = [NAME[m], ""] if i == 0 else ["", ""]
            lines.append(" & ".join(first + [ml] + vals) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_contrasts.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ Figure 1: paired differences vs tuned

FAM_COLOR = {"timestral209m": "#2a78d6", "timestral28m": "#1baf7a", "chronos2": "#eb6834",
             "timesfm25": "#9a9a9a", "xgb_default": "#c98500"}
CFG_MARK = {"none": "o", "past_only": "s", "known_future": "D", "all": "v"}


def fig_diffs():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    rows = FM9 + [("xgb_default", "all")]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.6), sharey=True)
    for j, (h, p) in enumerate(CELLS):
        for i, (met, ttl) in enumerate([("crps", "CRPS difference (EUR/MWh)"), ("pr_auc", "PR-AUC difference")]):
            ax = axes[i, j]
            ax.axvline(0, color="#444444", lw=0.6)
            for k, (m, c) in enumerate(rows):
                r = PD_T[(PD_T.variant == "standard") & (PD_T.stratum == "all") & (PD_T.subset == "all")
                         & (PD_T.block == "1d") & (PD_T.horizon == h) & (PD_T.period == p) & (PD_T.model == m)
                         & (PD_T.config == c) & (PD_T.metric == met)].iloc[0]
                y = len(rows) - 1 - k
                col = FAM_COLOR[m]
                sig = (r.p_holm < ALPHA) if r.holm_member else (r.p_boot < ALPHA)
                ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=1.2, solid_capstyle="round")
                ax.plot(r.estimate, y, marker=CFG_MARK[c], ms=4.5, color=col,
                        mfc=col if sig else "white", mew=1.0, ls="none")
            ax.set_ylim(-0.7, len(rows) - 0.3)
            ax.grid(axis="x", color="#dddddd", lw=0.5)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(CELL_LBL[(h, p)], fontsize=8.5)
            if j == 0:
                ax.set_ylabel(ttl.split(" difference")[0])
            ax.set_xlabel(ttl if j == 0 else ttl.split(" (")[0].replace(" difference", " diff."), fontsize=7)
    lbl = [f"{NAME[m]} {c}" if m != "xgb_default" else "XGBoost default" for m, c in rows]
    axes[0, 0].set_yticks(range(len(rows)))
    axes[0, 0].set_yticklabels(lbl[::-1], fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_paired_diffs.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 2: reliability

def fig_reliability():
    nom = [20, 30, 40, 50, 60, 70, 80, 90, 98]
    series = [("timestral209m", "past_only"), ("timestral28m", "none"), ("chronos2", "none"),
              ("timesfm25", "none"), ("xgb_tuned", "all"), ("xgb_default", "all")]
    col = dict(FAM_COLOR, xgb_tuned="#d55181")
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.6), sharex=True, sharey=True)
    for j, h in enumerate(("1h", "24h")):
        for i, p in enumerate(("test_a", "test_b")):
            ax = axes[i, j]
            ax.plot([15, 100], [0, 0], color="#444444", lw=0.6)
            for m, c in series:
                obs = [metric(h, p, m, c, f"rel_{q}").estimate * 100 - q for q in nom]
                ax.plot(nom, obs, color=col[m], lw=1.4 if m != "timesfm25" else 1.0,
                        ls="--" if m == "timesfm25" else "-", marker=CFG_MARK.get(c, "o"), ms=3.5,
                        label=f"{NAME[m]} {c}" if not m.startswith("xgb") else NAME[m])
            ax.set_title(f"{h.replace('h', ' h')}, test {PER[p]}", fontsize=8.5)
            ax.grid(color="#e5e5e5", lw=0.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 1:
                ax.set_xlabel("Nominal central interval (%)")
            if j == 0:
                ax.set_ylabel("Observed $-$ nominal coverage (pp)")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig2_reliability.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ Appendix tables

def table_realtime():
    rows = [("xgb_tuned", "all_realtime"), ("timestral209m", "none_realtime"), ("timestral28m", "none_realtime"),
            ("chronos2", "none_realtime"), ("timesfm25", "none_realtime")]
    lines = ["\\begin{tabular}{l llll}", "\\toprule",
             "Model & PR-AUC & $\\Delta$ PR-AUC [95\\% CI] (Holm $p$) & CRPS & $\\Delta$ CRPS [95\\% CI] (Holm $p$) \\\\",
             "\\midrule"]
    for p in ("test_a", "test_b"):
        n, k, b = cell_info("1h", p, variant="realtime")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{1 h, test {PER[p]} (real time): {n:,} origins, "
                     f"{k:,} spikes, base rate {b:.3f}}}}} \\\\")
        for m, c in rows:
            vals = []
            for met, f in (("pr_auc", "{:.3f}"), ("crps", "{:.2f}")):
                r = metric("1h", p, m, c, met, variant="realtime")
                vals.append(f.format(r.estimate))
                if m == "xgb_tuned":
                    vals.append("reference")
                else:
                    d = PD_T[(PD_T.variant == "realtime") & (PD_T.period == p) & (PD_T.model == m) & (PD_T.metric == met)
                             & (PD_T.block == "1d") & (PD_T.subset == "all")].iloc[0]
                    vals.append(f"{f.format(d.estimate)} [{f.format(d.ci_lo)}, {f.format(d.ci_hi)}] ({fp(d.p_holm)})")
            lines.append(" & ".join(grey(x, m) for x in [NAME[m]] + vals) + " \\\\")
        if p == "test_a":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_realtime.tex", "\n".join(lines) + "\n")


def table_sigcounts():
    s = SIG[(SIG.stratum == "all") & SIG.apply(lambda r: (r.model, r.config) in FM8, axis=1)]
    lines = ["\\begin{tabular}{ll rrr rrr}", "\\toprule",
             " & & \\multicolumn{3}{c}{1-day blocks} & \\multicolumn{3}{c}{7-day blocks} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
             "Metric & Cell & both & tuned & default & both & tuned & default \\\\", "\\midrule"]
    for met, ml in (("crps", "CRPS"), ("brier", "Brier"), ("pr_auc", "PR-AUC")):
        for h, p in CELLS:
            v = []
            for blk in ("1d", "7d"):
                g = s[(s.metric == met) & (s.horizon == h) & (s.period == p) & (s.block == blk)]
                v += [int(g.sig_both.sum()), int(g.sig_tuned.sum()), int(g.sig_default.sum())]
            lines.append(f"{ml if (h, p) == CELLS[0] else ''} & {CELL_LBL[(h, p)]} & " + " & ".join(map(str, v)) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_sigcounts.tex", "\n".join(lines) + "\n")


def table_vs_default():
    lines = ["\\begin{tabular}{ll rrrr}", "\\toprule",
             "Model & Config & " + " & ".join(CELL_LBL[c] for c in CELLS) + " \\\\", "\\midrule"]
    for met, ml, f in (("crps", "CRPS", "{:+.2f}"), ("pr_auc", "PR-AUC", "{:+.3f}"), ("brier", "Brier", "{:+.4f}")):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{ml}: configuration $-$ XGBoost default (Holm $p$, 1-day / 7-day)}}}} \\\\")
        for m, c in FM9 + [("xgb_tuned", "all")]:
            vals = []
            for h, p in CELLS:
                g = PD_D[(PD_D.horizon == h) & (PD_D.period == p) & (PD_D.model == m) & (PD_D.config == c)
                         & (PD_D.metric == met) & (PD_D.stratum == "all") & (PD_D.subset == "all")]
                r1, r7 = g[g.block == "1d"].iloc[0], g[g.block == "7d"].iloc[0]
                pcol = "p_holm" if r1.holm_member else "p_boot"
                vals.append(f"{f.format(r1.estimate)} ({fp(r1[pcol])} / {fp(r7[pcol])})")
            lines.append(" & ".join(grey(x, m) for x in [NAME[m], CFG[c]] + vals) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_vs_default.tex", "\n".join(lines) + "\n")


def table_vs_tuned_7d():
    lines = ["\\begin{tabular}{ll rrrr}", "\\toprule",
             "Model & Config & " + " & ".join(CELL_LBL[c] for c in CELLS) + " \\\\", "\\midrule"]
    for met, ml, f in (("crps", "CRPS", "{:+.2f}"), ("pr_auc", "PR-AUC", "{:+.3f}"), ("brier", "Brier", "{:+.4f}")):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{ml}: configuration $-$ XGBoost tuned (Holm $p$, 1-day / 7-day)}}}} \\\\")
        for m, c in FM9 + [("xgb_default", "all")]:
            vals = []
            for h, p in CELLS:
                g = PD_T[(PD_T.variant == "standard") & (PD_T.horizon == h) & (PD_T.period == p) & (PD_T.model == m)
                         & (PD_T.config == c) & (PD_T.metric == met) & (PD_T.stratum == "all") & (PD_T.subset == "all")]
                r1, r7 = g[g.block == "1d"].iloc[0], g[g.block == "7d"].iloc[0]
                pcol = "p_holm" if r1.holm_member else "p_boot"
                vals.append(f"{f.format(r1.estimate)} ({fp(r1[pcol])} / {fp(r7[pcol])})")
            lines.append(" & ".join(grey(x, m) for x in [NAME[m], CFG[c]] + vals) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_vs_tuned.tex", "\n".join(lines) + "\n")


def table_nogap():
    d = PD_T[(PD_T.variant == "standard") & (PD_T.stratum == "all") & PD_T.holm_member & (PD_T.block == "1d")]
    d = d[d.apply(lambda r: (r.model, r.config) in FM8, axis=1)]
    lines = ["\\begin{tabular}{ll rr rr}", "\\toprule",
             " & & \\multicolumn{2}{c}{All targets} & \\multicolumn{2}{c}{Gap targets excluded} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
             "Metric & Cell & Holm sig. & better & Holm sig. & better \\\\", "\\midrule"]
    for met, ml in (("crps", "CRPS"), ("brier", "Brier"), ("pr_auc", "PR-AUC")):
        for h, p in CELLS:
            v = []
            for sub in ("all", "nogap"):
                g = d[(d.metric == met) & (d.horizon == h) & (d.period == p) & (d.subset == sub)]
                better = (g.estimate > 0) if met == "pr_auc" else (g.estimate < 0)
                v += [int((g.p_holm < ALPHA).sum()), int(better.sum())]
            lines.append(f"{ml if (h, p) == CELLS[0] else ''} & {CELL_LBL[(h, p)]} & " + " & ".join(map(str, v)) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_nogap.tex", "\n".join(lines) + "\n")
    # base counts without gaps
    rows = []
    for h, p in CELLS:
        n, k, b = cell_info(h, p, subset="nogap")
        rows.append(f"{CELL_LBL[(h, p)]}: {n:,} origins, {k:,} spikes, base rate {b:.3f}")
    write("txt_nogap_counts.tex", "; ".join(rows) + ".\n")


def table_contrasts_full():
    out = []
    mets = CMET + [("prec_top5", "P@5\\%", "{:+.3f}"), ("prec_top10", "P@10\\%", "{:+.3f}")]
    for h, p in CELLS:
        lines = ["\\begin{tabular}{ll rlr lr}", "\\toprule",
                 "Contrast & Metric & Diff. & 1-day 95\\% CI & $p$ & 7-day 95\\% CI & $p$ \\\\", "\\midrule"]
        for m, c in CONTR:
            for i, (met, ml, f) in enumerate(mets):
                r = CON_O[(CON_O.horizon == h) & (CON_O.period == p) & (CON_O.model == m) & (CON_O.config == c)
                          & (CON_O.metric == met)].iloc[0]
                f0 = f.replace("+", "")
                first = f"{NAME[m]} {CFG[c]} $-$ {TT_NONE}" if i == 0 else ""
                lines.append(f"{first} & {ml} & {f.format(r.estimate_1d)} & [{f0.format(r.ci_lo_1d)}, {f0.format(r.ci_hi_1d)}] & "
                             f"{fp(r.p_boot_1d)} & [{f0.format(r.ci_lo_7d)}, {f0.format(r.ci_hi_7d)}] & {fp(r.p_boot_7d)} \\\\")
            lines.append("\\addlinespace[2pt]")
        lines += ["\\bottomrule", "\\end{tabular}"]
        cap = (f"Within-family covariate contrasts with intervals, {CELL_LBL[(h, p)].replace(' h', '\\,h')}, all origins "
               "(configuration minus \\cfg{none}; post hoc, deviation entry 16). Raw bootstrap $p$, no multiplicity "
               "correction; CRPS in \\EUR.")
        out.append("\\begin{table}[H]\n\\centering\\small\\renewcommand{\\arraystretch}{0.92}\n\\caption{" + cap + "}\n\\label{tab:contrfull_" + h + "_" + p
                   + "}\n\\begin{adjustbox}{max width=\\textwidth}\n" + "\n".join(lines)
                   + "\n\\end{adjustbox}\n\\end{table}")
    write("tab_app_contrasts_full.tex", "\n\n".join(out) + "\n")


def table_did():
    lines = ["\\begin{tabular}{lll rrr}", "\\toprule",
             "Period & Model & Metric & publ. [95\\% CI] & not publ. [95\\% CI] & DiD [1-day CI] [7-day CI] \\\\", "\\midrule"]
    for p in ("test_a", "test_b"):
        for m in ("timestral209m", "timestral28m", "chronos2"):
            for met, ml, f in (("pr_auc", "PR-AUC", "{:+.3f}"), ("crps", "CRPS", "{:+.2f}")):
                g = DID[(DID.period == p) & (DID.model == m) & (DID.metric == met)]
                r1, r7 = g[g.block == "1d"].iloc[0], g[g.block == "7d"].iloc[0]
                f0 = f.replace("+", "")
                lines.append(f"{PER[p]} & {NAME[m]} & {ml} & {f.format(r1.kf_minus_none_published)} "
                             f"[{f0.format(r1.ci_pub_lo)}, {f0.format(r1.ci_pub_hi)}] & {f.format(r1.kf_minus_none_not_published)} "
                             f"[{f0.format(r1.ci_np_lo)}, {f0.format(r1.ci_np_hi)}] & {f.format(r1.did)} "
                             f"[{f0.format(r1.did_ci_lo)}, {f0.format(r1.did_ci_hi)}] [{f0.format(r7.did_ci_lo)}, {f0.format(r7.did_ci_hi)}] \\\\")
        if p == "test_a":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_did.tex", "\n".join(lines) + "\n")


def table_timesfm():
    lines = ["\\begin{tabular}{l rrrrrr}", "\\toprule",
             "Cell & PR-AUC & Brier & CRPS & Cov.\\ 80\\% & Cov.\\ 90\\% & Cov.\\ 98\\% \\\\", "\\midrule"]
    for h, p in CELLS:
        v = [metric(h, p, "timesfm25", "none", x).estimate for x in ("pr_auc", "brier", "crps", "cov_10_90", "cov_5_95", "rel_98")]
        lines.append(f"{CELL_LBL[(h, p)]} & {v[0]:.3f} & {v[1]:.4f} & {v[2]:.2f} & {v[3]:.3f} & {v[4]:.3f} & {v[5]:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_timesfm.tex", "\n".join(lines) + "\n")


def table_precision():
    lines = ["\\begin{tabular}{ll " + "rr" * 4 + "}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{CELL_LBL[c]}}}" for c in CELLS) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(4)),
             "Model & Config & " + " & ".join(["P@5\\% & P@10\\%"] * 4) + " \\\\", "\\midrule"]
    for m, c in ROWS:
        vals = []
        for h, p in CELLS:
            for met in ("prec_top5", "prec_top10"):
                r = PD_T[(PD_T.variant == "standard") & (PD_T.horizon == h) & (PD_T.period == p) & (PD_T.model == m)
                         & (PD_T.config == c) & (PD_T.metric == met) & (PD_T.stratum == "all") & (PD_T.subset == "all")
                         & (PD_T.block == "1d") & PD_T.holm_member]
                mk = ("$^{\\mathrm{t}}$" if len(r) and r.iloc[0].p_holm < ALPHA
                      and favourable(met, r.iloc[0].estimate) else "")
                vals.append(f"{metric(h, p, m, c, met).estimate:.3f}{mk}")
        lines.append(" & ".join(grey(x, m) for x in [NAME[m], CFG[c]] + vals) + " \\\\")
        if (m, c) in (("seasonal_persistence", "-"), ("xgb_default", "all")):
            lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_precision.tex", "\n".join(lines) + "\n")


def table_prices():
    lines = ["\\begin{tabular}{l rrrrrrrr}", "\\toprule",
             "Month (UTC) & Mean & SD & Median & P99 & Spikes & Rate & P90 thr.\\ (median) & Gap share \\\\", "\\midrule"]
    for _, r in PS.iterrows():
        mon = f"Test {PER[r.period]}" + (" (gaps excl.)" if r.subset == "nogap" else "") if r.month == "all" else r.month
        if r.month == "all" and r.subset == "all" and r.period == "test_b":
            lines.append("\\midrule")
        lines.append(f"{mon} & {r['mean']:.1f} & {r.sd:.1f} & {r['median']:.1f} & {r.p99:.1f} & {int(r.n_spikes):,} & "
                     f"{r.spike_rate:.3f} & {r.thr_median:.1f} & {r.gap_share:.3f} \\\\")
    lines += ["\\midrule", "\\multicolumn{9}{l}{90-day P90 threshold (EUR/MWh) at start / middle / end of period: " +
              "; ".join(f"{PER[p]}: " + " / ".join(f"{v:.0f}" for v in THR[THR.period == p].threshold)
                        for p in ("test_a", "test_b")) + "} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    write("tab_app_prices.tex", "\n".join(lines) + "\n")


def table_train_prices():
    lines = ["\\begin{tabular}{l rrrrrrrr}", "\\toprule",
             "Month (UTC) & Mean & SD & Median & P99 & Spikes & Rate & P90 thr.\\ (median) & Gap share \\\\", "\\midrule"]
    for _, r in PS_TR.iterrows():
        mon = ("Training" + (" (gaps excl.)" if r.subset == "nogap" else "")) if r.month == "all" else r.month
        lines.append(f"{mon} & {r['mean']:.1f} & {r.sd:.1f} & {r['median']:.1f} & {r.p99:.1f} & {int(r.n_spikes):,} & "
                     f"{r.spike_rate:.3f} & {r.thr_median:.1f} & {r.gap_share:.3f} \\\\")
        if r.month == "all" and r.subset == "nogap":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_prices_train.tex", "\n".join(lines) + "\n")


def table_models():
    """Pinned revisions from MODELS.md, checked against configs/fm_models.json."""
    import json
    cfg = json.loads((ROOT / "configs" / "fm_models.json").read_text())["models"]
    rev = {v["repo"]: v["revision"] for v in cfg.values()}
    md = (ROOT / "MODELS.md").read_text().split("## Foundation models")[1].split("\n## ")[0]
    rows = [r.strip().strip("|").split("|") for r in md.splitlines() if r.startswith("| ") and "`" in r]
    lines = ["\\begin{tabular}{lll}", "\\toprule", "Model & Hugging Face repository & Revision (commit) \\\\", "\\midrule"]
    for r in rows:
        name, repo, commit = (x.strip() for x in r[:3])
        commit = commit.strip("`")
        assert rev[repo] == commit, (repo, commit)
        lines.append(f"{name.replace(' 200M', '~200M')} & \\texttt{{{repo}}} & \\texttt{{{commit}}} \\\\")
    assert len(rows) == len(cfg)
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_models.tex", "\n".join(lines) + "\n")


def table_xgb():
    """Selected XGBoost hyperparameters (all features) from configs/xgb_selected*.json."""
    import json
    rows = []
    for fn, var in (("xgb_selected.json", "standard"), ("xgb_selected_realtime.json", "real time")):
        sel = json.loads((ROOT / "configs" / fn).read_text())["selected"]
        for h in ("1h", "24h"):
            if h in sel and "all" in sel[h]:
                rows.append((f"{h.replace('h', ' h')}, {var}", sel[h]["all"]))
    lines = ["\\begin{tabular}{l r rrrrr rr l}", "\\toprule",
             "Horizon, inputs & Search no. & \\texttt{max\\_depth} & \\texttt{learning\\_rate} & "
             "\\texttt{min\\_child\\_weight} & \\texttt{subsample} & \\texttt{colsample\\_bytree} & "
             "\\texttt{reg\\_lambda} & Trees & CV CRPS (fold 1 / 2) \\\\", "\\midrule"]
    for lbl, r in rows:
        q = r["params"]
        lines.append(f"{lbl} & {r['config_id']} & {q['max_depth']} & {q['learning_rate']:.4f} & "
                     f"{q['min_child_weight']:.1f} & {q['subsample']:.3f} & {q['colsample_bytree']:.3f} & "
                     f"{q['reg_lambda']:.2f} & {r['refit_trees']:,} & {r['cv_crps_fold1']:.2f} / {r['cv_crps_fold2']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_app_xgb.tex", "\n".join(lines) + "\n")


if __name__ == "__main__":
    table_main("1h")
    table_main("24h")
    table_strata()
    table_contrasts()
    fig_diffs()
    fig_reliability()
    table_realtime()
    table_sigcounts()
    table_vs_default()
    table_vs_tuned_7d()
    table_nogap()
    table_contrasts_full()
    table_did()
    table_timesfm()
    table_precision()
    table_prices()
    table_train_prices()
    table_models()
    table_xgb()
    print("written:", sorted(p.name for p in GEN.iterdir()), sorted(p.name for p in FIG.iterdir()))
