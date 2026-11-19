"""Week 11: where the models succeed and fail, by language pair.

On the positions every compared run scores (as in scripts/compare.py), with the 3 seeds of a
model pooled (their counts summed; the seeds differ by at most 0.001 F1):

1. duration_per_class.csv: precision / recall / F1 of each duration class (1-2, 3-6, 7+) per stratum,
   and duration_confusion.csv: the 3x3 confusion matrix per stratum.
2. switch_by_context.csv: switch precision / recall / F1 split by the context of the position:
   - punct: what was typed right after word t (none, comma-like, sentence-final, other);
   - position: index of word t in the sentence (0-2, 3-5, 6-10, 11+);
   - direction (true switch points only, so recall only): into the second language of the pair
     (English, or French for German-French) or back to the first.
   These are evaluation breakdowns, so they may use the true labels; no model sees them.
3. unscored_switches.csv: switch points that one model can score and another cannot (subword
   tokenization), per stratum, with how often the model that can score them gets them right.
4. switch_f1_by_pair.png / .pdf: switch F1 per pair with 95% intervals (from a compare.py output).

Run: python -m scripts.analyze_errors [--comparison week11_pairs] [--out-name week11] [--xglm-tag _align2]
                                      [--extended-punct]
Output: results/analysis/<out-name>/

--xglm-tag selects re-scored XGLM runs (e.g. _align2, after the week 12 alignment fix).
--extended-punct also counts the Arabic comma, semicolon and question mark and the Devanagari danda
as comma-like or sentence-final. src/features.py does not include them (the frozen baselines were
trained with it), so without this flag they fall into "other" (Arabic: 28% of switches, Devanagari
Hindi: 11%). The defaults reproduce the week 11 results.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare import load, position_key
from src.features import COMMA, FINAL
from src.labels import IGNORE

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "sentences"
ANALYSIS = ROOT / "results" / "analysis"
EXTRA_COMMA = set("،؛")          # Arabic comma, Arabic semicolon
EXTRA_FINAL = set("؟।॥")   # Arabic question mark, Devanagari danda and double danda


def groups(xglm_tag: str = "") -> dict[str, list[str]]:
    """Model label -> validation runs (seeds pooled)."""
    xglm = [f"xglm_lamdur0.5_s20000_val{xglm_tag}_seed{s}" if xglm_tag else f"xglm_lamdur0.5_s20000_seed{s}"
            for s in (13, 14, 15)]
    return {"lexical": ["lexical_val_seed13"], "xlmr": [f"xlmr_lamdur0.5_s20000_seed{s}" for s in (13, 14, 15)],
            "xglm": xglm}


def punct_class(text: str, end: int, next_start: int, extended: bool = False) -> str:
    """What was typed between word t and word t+1: none, comma, final or other."""
    gap = set(text[end:next_start]) - {" ", "\t", "\n"}
    comma, final = COMMA | (EXTRA_COMMA if extended else set()), FINAL | (EXTRA_FINAL if extended else set())
    return "final" if gap & final else "comma" if gap & comma else "other" if gap else "none"
DUR = ["1-2", "3-6", "7+"]
POS_EDGES = [(0, 2, "0-2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 10**6, "11+")]


def contexts(split: str = "val", extended: bool = False) -> pd.DataFrame:
    """Context of every target position, keyed like the predictions; read one data file at a time."""
    parts = []
    for part in sorted(PROCESSED.glob("part-*.parquet")):
        df = pd.read_parquet(part, columns=["row_id", "sent_idx", "text", "starts", "ends", "langs", "y_sw",
                                            "second_language"], filters=[("split", "==", split)])
        rows = []
        for r in df.itertuples(index=False):
            for t, y in enumerate(r.y_sw):
                if y == IGNORE:
                    continue
                punct = punct_class(r.text, r.ends[t], r.starts[t + 1], extended)
                pos = next(name for lo, hi, name in POS_EDGES if lo <= t <= hi)
                direction = ("into_L2" if r.langs[t + 1] == r.second_language else "into_L1") if y == 1 else ""
                rows.append((r.row_id, r.sent_idx, t, punct, pos, direction))
        parts.append(pd.DataFrame(rows, columns=["row_id", "sent_idx", "word_pos", "punct", "position", "direction"]))
    d = pd.concat(parts, ignore_index=True)
    d["key"] = position_key(d)
    return d.drop(columns=["row_id", "sent_idx", "word_pos"]).astype(
        {"punct": "category", "position": "category", "direction": "category"})


def prf(tp, fp, fn):
    with np.errstate(invalid="ignore", divide="ignore"):
        p, r = tp / (tp + fp), tp / (tp + fn)
        return p, r, 2 * tp / (2 * tp + fp + fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison", default="week11_pairs", help="compare.py output used for the figure")
    ap.add_argument("--out-name", default="week11", help="folder under results/analysis/")
    ap.add_argument("--xglm-tag", default="", help="re-scored XGLM runs, e.g. _align2")
    ap.add_argument("--extended-punct", action="store_true", help="count Arabic and Devanagari marks")
    args = ap.parse_args()
    OUT = ANALYSIS / args.out_name
    OUT.mkdir(parents=True, exist_ok=True)

    preds = {g: [load(r) for r in runs] for g, runs in groups(args.xglm_tag).items()}
    all_keys = {g: d[0].key.to_numpy() for g, d in preds.items()}
    shared = None
    for k in all_keys.values():
        shared = k if shared is None else np.intersect1d(shared, k, assume_unique=True)

    # 3. switch points that one model scores and another cannot (before restricting to shared positions)
    unscored = []
    for g, d in preds.items():
        sw = d[0][d[0].y_sw == 1]
        for other, ok in all_keys.items():
            if other == g:
                continue
            missing = sw[~sw.key.isin(ok)]
            indexed = [run.set_index("key").sw_pred for run in d]
            for st, grp in missing.groupby("strata", observed=True):
                total = int((sw.strata == st).sum())
                hit = np.mean([int((s.loc[grp.key] == 1).sum()) for s in indexed])
                unscored.append({"scored_by": g, "not_scored_by": other, "strata": st, "switch_points": total,
                                 "not_scorable": len(grp), "share": len(grp) / total,
                                 "recall_of_scorer_on_them": hit / len(grp)})
    pd.DataFrame(unscored).round(4).to_csv(OUT / "unscored_switches.csv", index=False)

    ctx = contexts(extended=args.extended_punct)
    ctx = ctx[ctx.key.isin(shared)].set_index("key").sort_index()
    dur_rows, cm_rows, ctx_rows = [], [], []
    for g, runs in preds.items():
        runs = [r[r.key.isin(shared)].set_index("key").sort_index() for r in runs]
        base = runs[0]
        assert (base.index == ctx.index).all()
        y, yd, strata = base.y_sw.to_numpy(), base.y_dur.to_numpy(), base.strata.to_numpy()
        for st in sorted(np.unique(strata)):
            m = strata == st
            # duration, pooled over seeds, on true switch points
            cm = np.zeros((3, 3), int)
            for run in runs:
                dm = m & (y == 1) & (yd != IGNORE)
                np.add.at(cm, (yd[dm], run.dur_pred.to_numpy()[dm]), 1)
            for c in range(3):
                tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c].sum() - cm[c, c]
                p, r, f = prf(tp, fp, fn)
                dur_rows.append({"model": g, "strata": st, "class": DUR[c], "support": cm[c].sum() // len(runs),
                                 "precision": p, "recall": r, "f1": f})
            cm_rows.append({"model": g, "strata": st, **{f"true_{DUR[i]}_pred_{DUR[j]}": cm[i, j] // len(runs)
                                                          for i in range(3) for j in range(3)}})
            # switch detection by context
            for kind in ("punct", "position", "direction"):
                col = ctx[kind].to_numpy()
                for val in sorted(set(col[m]) - {""}):
                    sel = m & (col == val)
                    tp = sum(int(((run.sw_pred.to_numpy() == 1) & (y == 1) & sel).sum()) for run in runs)
                    fp = sum(int(((run.sw_pred.to_numpy() == 1) & (y == 0) & sel).sum()) for run in runs)
                    fn = sum(int(((run.sw_pred.to_numpy() == 0) & (y == 1) & sel).sum()) for run in runs)
                    p, r, f = prf(tp, fp, fn)
                    ctx_rows.append({"model": g, "strata": st, "context": kind, "value": val,
                                     "positions": int(sel.sum()), "switch_points": int((y[sel] == 1).sum()),
                                     "switch_rate": float((y[sel] == 1).mean()),
                                     "precision": p if kind != "direction" else np.nan, "recall": r,
                                     "f1": f if kind != "direction" else np.nan})
    pd.DataFrame(dur_rows).round(4).to_csv(OUT / "duration_per_class.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(OUT / "duration_confusion.csv", index=False)
    pd.DataFrame(ctx_rows).round(4).to_csv(OUT / "switch_by_context.csv", index=False)
    del preds

    # 4. figure (matplotlib only; importing torch alongside it breaks OpenMP on Windows)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ps = pd.read_csv(ROOT / "results" / "comparisons" / args.comparison / "per_strata.csv")
    xglm_group = f"xglm_lamdur0.5_s20000_val{args.xglm_tag}" if args.xglm_tag else "xglm_lamdur0.5_s20000"
    labels = {"logreg_val": "Logistic regression", "lexical_val": "Lexical logistic regression",
              "xlmr_lamdur0.5_s20000": "XLM-R (causal mask)", xglm_group: "XGLM"}
    colors = {"logreg_val": "#9aa5b1", "lexical_val": "#5f6c7b", "xlmr_lamdur0.5_s20000": "#2a7ab9",
              xglm_group: "#d9622b"}
    ps = ps[ps.group.isin(labels)]
    order = ps[ps.group == xglm_group].sort_values("sw_f1").strata.tolist()
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for i, (g, lab) in enumerate(labels.items()):
        t = ps[ps.group == g].set_index("strata").loc[order]
        yy = np.arange(len(order)) + (i - 1.5) * 0.18
        ax.errorbar(t.sw_f1, yy, xerr=[t.sw_f1 - t.sw_f1_ci_lo, t.sw_f1_ci_hi - t.sw_f1], fmt="o", ms=4,
                    color=colors[g], label=lab, capsize=2, lw=1)
    ax.set_yticks(np.arange(len(order)), [s.replace("-English", "").replace("Philippines", "Filipino")
                                          for s in order])
    ax.set_xlabel("Switch F1 (validation, shared positions, 95% interval)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"switch_f1_by_pair.{ext}", dpi=200)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
