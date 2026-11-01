"""Figures for the ACM-format Project Update 2 report (reports/update2_acm/figures/).

Reads only committed result tables (results/comparisons, results/analysis), so they can be
regenerated anywhere. Same style as scripts/make_paper_figures.py: no titles inside the image
(the LaTeX caption carries them), small fonts, column width.

Run: python -m scripts.make_update2_figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "update2_acm" / "figures"

SURFACE, INK2, MUTED, GRID, AXIS = "#ffffff", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MODELS = {  # comparison group (test) / analysis label -> (legend, color)
    "logreg": ("Logistic regression", "#b4b2a9"),
    "lexical": ("Lexical logistic regression", "#6b6a64"),
    "xlmr": ("XLM-R (causal mask)", "#2a78d6"),
    "xglm": ("XGLM", "#d9622b"),
}
GROUPS = {"logreg_test": "logreg", "lexical_test": "lexical", "xlmr_lamdur0.5_s20000_test": "xlmr",
          "xglm_lamdur0.5_s20000_test": "xglm"}

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"], "font.size": 7,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def label(name: str) -> str:
    return name.replace("Philippines", "Filipino").replace("-English", "").replace("German-French", "German–French")


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def pair_f1() -> None:
    """Test switch F1 per stratum with 95% intervals, shared positions."""
    ps = pd.read_csv(ROOT / "results" / "comparisons" / "test_shared_positions" / "per_strata.csv")
    ps = ps[ps.group.isin(GROUPS)].assign(m=lambda d: d.group.map(GROUPS))
    order = ps[ps.m == "xglm"].sort_values("sw_f1").strata.tolist()
    fig, ax = plt.subplots(figsize=(3.35, 3.9))
    for i, (m, (name, color)) in enumerate(MODELS.items()):
        t = ps[ps.m == m].set_index("strata").loc[order]
        y = np.arange(len(order)) + (i - 1.5) * 0.19
        ax.errorbar(t.sw_f1, y, xerr=[t.sw_f1 - t.sw_f1_ci_lo, t.sw_f1_ci_hi - t.sw_f1], fmt="o", ms=2.6,
                    color=color, ecolor=color, elinewidth=0.8, capsize=1.2, label=name)
    ax.set_yticks(np.arange(len(order)), [label(s) for s in order])
    ax.set_xlabel("Switch F1 (test, 95% interval)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=6, frameon=False)
    save(fig, "pair_f1_test")


def context() -> None:
    """Validation switch F1 by what follows word t and by its position (macro over strata)."""
    s = pd.read_csv(ROOT / "results" / "analysis" / "week11" / "switch_by_context.csv")
    panels = [("punct", ["none", "comma", "final"], ["none", "comma", "end"],
               "Punctuation after word $t$"),
              ("position", ["0-2", "3-5", "6-10", "11+"], ["0–2", "3–5", "6–10", "11+"], "Position of word $t$")]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.7), sharey=True,
                             gridspec_kw={"width_ratios": [3, 4], "wspace": 0.12})
    for ax, (kind, values, ticks, xlabel) in zip(axes, panels):
        t = s[s.context == kind].groupby(["value", "model"]).f1.mean().unstack("model")
        x = np.arange(len(values))
        for i, m in enumerate(["lexical", "xlmr", "xglm"]):
            name, color = MODELS[m]
            ax.bar(x + (i - 1) * 0.26, t.loc[values, m], width=0.25, color=color, label=name)
        ax.set_xticks(x, ticks)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Switch F1 (validation)")
    axes[1].legend(loc="upper left", fontsize=5.5, frameon=False)
    save(fig, "switch_by_context")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pair_f1()
    context()
    print(f"saved figures to {OUT}")


if __name__ == "__main__":
    main()
