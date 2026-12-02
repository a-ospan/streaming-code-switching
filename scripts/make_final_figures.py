"""Figures for the final ACM report (reports/final_acm/figures/).

Reads only committed result tables. Same style as scripts/make_update2_figures.py (column width,
small fonts, no titles inside the image), with the week 12 corrections: XGLM re-scored after the
alignment fix (*_align2) and punctuation analysis with Arabic and Devanagari marks.

Run: python -m scripts.make_final_figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final_acm" / "figures"
RES = ROOT / "results"

SURFACE, INK2, MUTED, GRID, AXIS = "#ffffff", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MODELS = {"logreg": ("Logistic regression", "#b4b2a9"), "lexical": ("Lexical logistic regression", "#6b6a64"),
          "xlmr": ("XLM-R (causal mask)", "#2a78d6"), "xglm": ("XGLM", "#d9622b")}
TEST_GROUPS = {"logreg_test": "logreg", "lexical_test": "lexical", "xlmr_lamdur0.5_s20000_test": "xlmr",
               "xglm_lamdur0.5_s20000_test_align2": "xglm"}

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"], "font.size": 7,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def label(name: str) -> str:
    return name.replace("Philippines", "Filipino").replace("-English", "").replace("German-French", "German–French")


def style(ax, axis="x") -> None:
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def pair_f1() -> None:
    """Test switch F1 per stratum with 95% intervals (positions every model scores)."""
    ps = pd.read_csv(RES / "comparisons" / "test_shared_positions_align2" / "per_strata.csv")
    ps = ps[ps.group.isin(TEST_GROUPS)].assign(m=lambda d: d.group.map(TEST_GROUPS))
    order = ps[ps.m == "xglm"].sort_values("sw_f1").strata.tolist()
    fig, ax = plt.subplots(figsize=(3.35, 3.9))
    for i, (m, (name, color)) in enumerate(MODELS.items()):
        t = ps[ps.m == m].set_index("strata").loc[order]
        y = np.arange(len(order)) + (i - 1.5) * 0.19
        ax.errorbar(t.sw_f1, y, xerr=[t.sw_f1 - t.sw_f1_ci_lo, t.sw_f1_ci_hi - t.sw_f1], fmt="o", ms=2.6,
                    color=color, ecolor=color, elinewidth=0.8, capsize=1.2, label=name)
    ax.set_yticks(np.arange(len(order)), [label(s) for s in order])
    ax.set_xlabel("Switch F1 (test, 95% interval)")
    style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=6, frameon=False)
    save(fig, "pair_f1_test")


def context() -> None:
    """Validation switch F1 by punctuation after word t and by its position (week 12 analysis)."""
    s = pd.read_csv(RES / "analysis" / "week12" / "switch_by_context.csv")
    panels = [("punct", ["none", "comma", "final"], ["none", "comma", "end"], "Punctuation after word $t$"),
              ("position", ["0-2", "3-5", "6-10", "11+"], ["0–2", "3–5", "6–10", "11+"], "Position of word $t$")]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.7), sharey=True, gridspec_kw={"width_ratios": [3, 4], "wspace": 0.12})
    for ax, (kind, values, ticks, xlabel) in zip(axes, panels):
        t = s[s.context == kind].groupby(["value", "model"]).f1.mean().unstack("model")
        x = np.arange(len(values))
        for i, m in enumerate(["lexical", "xlmr", "xglm"]):
            name, color = MODELS[m]
            ax.bar(x + (i - 1) * 0.26, t.loc[values, m], width=0.25, color=color, label=name)
        ax.set_xticks(x, ticks)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 1)
        style(ax, "y")
    axes[0].set_ylabel("Switch F1 (validation)")
    axes[1].legend(loc="upper left", fontsize=5.5, frameon=False)
    save(fig, "switch_by_context")


def lambda_grid() -> None:
    """Switch and duration F1 against the duration loss coefficient (XLM-R, 5,000 steps, validation)."""
    g = pd.read_csv(RES / "tuning" / "week12_lambda_dur_grid.csv")
    g = g[g.seed == 13].sort_values("lambda_dur")
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(3.35, 1.6))
    ax.plot(x, g.macro_sw_f1, "o-", color=MODELS["xlmr"][1], ms=3, lw=1, label="Switch F1")
    trained = g.lambda_dur > 0
    ax.plot(x[trained.to_numpy()], g.macro_dur_macro_f1[trained], "s--", color=INK2, ms=3, lw=1, label="Duration macro-F1")
    for xi, v in zip(x, g.macro_sw_f1):
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=5.5, color=INK2)
    ax.set_xticks(x, [f"{v:g}" for v in g.lambda_dur])
    ax.set_xlabel(r"Duration loss coefficient $\lambda_{dur}$ (0 = switch only)")
    ax.set_ylim(0.55, 0.72)
    style(ax, "y")
    ax.legend(loc="center right", fontsize=5.5, frameon=False)
    save(fig, "lambda_grid")


def standardization() -> None:
    """XGLM recall per stratum, observed and with the average mix of switch types (validation)."""
    s = pd.read_csv(RES / "analysis" / "week12" / "standardized_recall.csv", index_col=0)
    s = s.sort_values("recall_observed")
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(3.35, 2.9))
    ax.hlines(y, s.recall_observed, s.recall_standardized, color=GRID, lw=1.2)
    ax.plot(s.recall_observed, y, "o", color=MODELS["xglm"][1], ms=3.2, label="Observed mix of switch types")
    ax.plot(s.recall_standardized, y, "o", mfc="white", mec=INK2, ms=3.2, label="Average mix (standardized)")
    ax.set_yticks(y, [label(i) for i in s.index])
    ax.set_xlabel("XGLM recall on switch points (validation)")
    style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=5.5, frameon=False)
    save(fig, "standardization")


def dataset_table() -> None:
    """LaTeX table of corpus statistics per stratum (all splits), from results/data_summary.csv."""
    d = pd.read_csv(RES / "data_summary.csv").groupby("strata")[["sentences", "tokens", "positions", "switches"]].sum()
    d = d.sort_values("sentences", ascending=False)
    rows = []
    for name, r in d.iterrows():
        rows.append(f"{label(name).replace('–', '--')} & {r.sentences:,} & {r.tokens / 1e3:,.0f}k & "
                    f"{r.tokens / r.sentences:.1f} & {100 * r.switches / r.positions:.1f}\\% \\\\")
    tot = d.sum()
    rows.append("\\midrule")
    rows.append(f"Total & {tot.sentences:,} & {tot.tokens / 1e6:.1f}M & {tot.tokens / tot.sentences:.1f} & "
                f"{100 * tot.switches / tot.positions:.1f}\\% \\\\")
    (OUT.parent / "tables").mkdir(exist_ok=True)
    (OUT.parent / "tables" / "dataset.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dataset_table()
    pair_f1()
    context()
    lambda_grid()
    standardization()
    print(f"saved figures to {OUT}")


if __name__ == "__main__":
    main()
