"""Week 12: what explains the gaps between language pairs?

Every model ranks the 16 strata in the same order, so part of the difficulty belongs to the pairs
themselves. This script relates each stratum's switch F1 to measurable properties of its switches
and tests how much of the gap disappears when the pairs are given the same mix of switch types.
Validation split only; XGLM uses the runs re-scored after the week 12 alignment fix.

1. pair_properties.csv, one row per stratum:
   - switch_rate: share of target positions that are switch points;
   - punct_share: share of switch points right after a comma-like or sentence-final mark (Arabic and
     Devanagari marks included, see analyze_errors.py --extended-punct);
   - insertion_share: share of switch points whose new segment lasts 1-2 tokens;
   - return_share: share of switch points going back to the first language of the pair;
   - mixed_script: the two languages use different scripts (Hindi romanized counts as Latin);
   - f1_xglm, f1_lexical: switch F1 on the positions every model scores (compare.py output).
2. gap_correlations.csv: Spearman rank correlation of each property with f1_xglm and f1_lexical
   over the 16 strata (descriptive: 16 points).
3. standardized_recall.csv: XGLM recall on switch points (3 seeds pooled) in 4 cells, after
   punctuation or not x insertion (1-2) or longer, and each stratum's recall recomputed with the
   AVERAGE cell mix over strata (direct standardization). If the spread across strata shrinks, the
   mix of switch types explains that part of the gap; what remains is difficulty within each type.

Run: python -m scripts.explain_gaps [--comparison val_shared_positions_align2] [--xglm-tag _align2]
Output: results/analysis/week12/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.analyze_errors import contexts, groups
from scripts.compare import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis" / "week12"
MIXED_SCRIPT = {"Arabic-English", "Cantonese-English", "Chinese-English", "Hindi-English (Devanagari)",
                "Japanese-English", "Korean-English", "Russian-English"}
PROPERTIES = ["switch_rate", "punct_share", "insertion_share", "return_share", "mixed_script"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison", default="val_shared_positions_align2", help="compare.py output with per-stratum F1")
    ap.add_argument("--xglm-tag", default="_align2")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # every validation target position (the lexical baseline scores all of them), with its context
    base = load("lexical_val_seed13")[["key", "strata", "y_sw", "y_dur"]]
    ctx = contexts(extended=True).set_index("key")
    base = base.join(ctx, on="key")
    sw = base[base.y_sw == 1].copy()
    sw["after_punct"] = sw.punct.isin(["comma", "final"])
    sw["insertion"] = sw.y_dur == 0

    # 1. properties per stratum
    props = pd.DataFrame({
        "switch_rate": base.groupby("strata", observed=True).y_sw.mean(),
        "punct_share": sw.groupby("strata", observed=True).after_punct.mean(),
        "insertion_share": sw.groupby("strata", observed=True).insertion.mean(),
        "return_share": sw.groupby("strata", observed=True).direction.apply(lambda d: (d == "into_L1").mean()),
    })
    props["mixed_script"] = [int(s in MIXED_SCRIPT) for s in props.index]
    ps = pd.read_csv(ROOT / "results" / "comparisons" / args.comparison / "per_strata.csv")
    xglm_group = next(g for g in ps.group.unique() if g.startswith("xglm"))
    props["f1_xglm"] = ps[ps.group == xglm_group].set_index("strata").sw_f1
    props["f1_lexical"] = ps[ps.group.str.startswith("lexical")].set_index("strata").sw_f1
    props.sort_values("f1_xglm", ascending=False).round(4).to_csv(OUT / "pair_properties.csv")

    # 2. rank correlations over the 16 strata
    corr = []
    for prop in PROPERTIES:
        for model in ("f1_xglm", "f1_lexical"):
            rho, p = spearmanr(props[prop], props[model])
            corr.append({"property": prop, "f1_of": model, "spearman_rho": rho, "p_value": p})
    pd.DataFrame(corr).round(4).to_csv(OUT / "gap_correlations.csv", index=False)

    # 3. direct standardization of XGLM recall on switch points
    hits = np.zeros(len(sw))
    runs = groups(args.xglm_tag)["xglm"]
    for run in runs:
        pred = load(run).set_index("key").sw_pred
        hits += sw.key.map(pred).fillna(0).to_numpy() == 1   # a switch point a run cannot score counts as missed
    sw["recall"] = hits / len(runs)
    sw["cell"] = np.where(sw.after_punct, "punct", "no_punct") + "|" + np.where(sw.insertion, "1-2", "3+")
    cell_recall = sw.pivot_table(index="strata", columns="cell", values="recall", aggfunc="mean", observed=True)
    mix = sw.pivot_table(index="strata", columns="cell", values="recall", aggfunc="size", observed=True).fillna(0)
    mix = mix.div(mix.sum(axis=1), axis=0)
    avg_mix = mix.mean(axis=0)
    observed = (mix * cell_recall.fillna(0)).sum(axis=1)
    # a cell a stratum lacks takes that stratum's overall recall (only matters for the standardized value)
    filled = cell_recall.apply(lambda row: row.fillna(observed[row.name]), axis=1)
    standardized = (filled * avg_mix).sum(axis=1)
    std = pd.concat([observed.rename("recall_observed"), standardized.rename("recall_standardized"),
                     cell_recall.add_prefix("recall_"), mix.add_prefix("share_")], axis=1)
    std.sort_values("recall_observed", ascending=False).round(4).to_csv(OUT / "standardized_recall.csv")

    pd.set_option("display.width", 220)
    print(props.sort_values("f1_xglm", ascending=False).round(3).to_string(), "\n")
    print(pd.DataFrame(corr).round(3).to_string(), "\n")
    print(std[["recall_observed", "recall_standardized"]].sort_values("recall_observed", ascending=False).round(3).to_string())
    print(f"\nspread of XGLM recall across strata: observed sd {observed.std(ddof=0):.4f} "
          f"(range {observed.max() - observed.min():.3f}); with the average mix sd {standardized.std(ddof=0):.4f} "
          f"(range {standardized.max() - standardized.min():.3f})")
    print("average mix:", avg_mix.round(3).to_dict())
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
