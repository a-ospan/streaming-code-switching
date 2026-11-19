"""Week 12 fairness check: the logistic regression baseline trained on ALL training data.

The baselines in scripts/baselines.py were fitted on 3,000 sentences per stratum (838k positions),
while the transformers saw all 779k training sentences (14.4M positions). This script refits the
same logistic regression (same prefix features, stratum and stratum x language, same L2 penalty,
threshold chosen on training data) on every training position, to see how much of the gap to the
transformers comes from training-set size.

14.4M rows of one-hot features do not fit in laptop memory, but every feature is categorical, so
the positions collapse into a much smaller set of distinct feature rows. Each distinct row is
fitted once with its count as a weight, which gives exactly the same objective as fitting every
position (tests/test_baselines.py checks this). The training data is read one file at a time.

Run: python -m scripts.baseline_full_data [--eval-split val] [--seed 13]
Output: results/runs/logreg_full_<eval split>_seed<seed>/ (metrics + predictions.parquet)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from scripts.baselines import COLUMNS, PROCESSED, LogReg, build, design, one_hot, predictions_frame, save, summary
from src.features import CATEGORICAL, FEATURE_NAMES
from src.metrics import best_threshold, evaluate

GROUP_COLS = FEATURE_NAMES + ["strata"]


def grouped_training_rows() -> tuple[pd.DataFrame, int]:
    """Distinct (features, stratum, y_sw, y_dur) rows of the training split with their counts."""
    parts, n = [], 0
    for part in sorted(PROCESSED.glob("part-*.parquet")):
        df = pd.read_parquet(part, columns=COLUMNS, filters=[("split", "==", "train")])
        if df.empty:
            continue
        tr = build(df, lexical=False)
        d = pd.DataFrame(tr["X"], columns=FEATURE_NAMES)
        d["strata"], d["y_sw"], d["y_dur"] = tr["strata"], tr["y_sw"], tr["y_dur"]
        n += len(d)
        parts.append(d.value_counts().rename("count").reset_index())
        del df, tr, d
        print(f"  {part.name}: {n:,} positions so far", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    return rows.groupby(GROUP_COLS + ["y_sw", "y_dur"], as_index=False)["count"].sum(), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-split", default="val", choices=["val", "test"])
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    t0 = time.time()

    rows, n_positions = grouped_training_rows()
    print(f"training positions {n_positions:,} -> {len(rows):,} distinct rows ({time.time() - t0:.0f}s)")
    assert rows["count"].sum() == n_positions

    cat_cols = CATEGORICAL + ["strata", "strata_x_lang"]
    sw = rows.groupby(GROUP_COLS + ["y_sw"], as_index=False)["count"].sum()
    Zsw, columns = one_hot(design(sw[FEATURE_NAMES].to_numpy(), sw.strata.to_numpy()), cat_cols)
    sw_model = LogReg(seed=args.seed).fit(Zsw, sw.y_sw.to_numpy(), sample_weight=sw["count"].to_numpy())
    threshold = best_threshold(sw.y_sw.to_numpy(), sw_model.predict_proba(Zsw)[:, 1], sample_weight=sw["count"].to_numpy())

    du = rows[rows.y_sw == 1].groupby(GROUP_COLS + ["y_dur"], as_index=False)["count"].sum()
    Zdu, _ = one_hot(design(du[FEATURE_NAMES].to_numpy(), du.strata.to_numpy()), cat_cols, columns)
    dur_model = LogReg(seed=args.seed).fit(Zdu, du.y_dur.to_numpy(), sample_weight=du["count"].to_numpy())
    print(f"fitted on {len(sw):,} switch rows and {len(du):,} duration rows, threshold {threshold:.3f} "
          f"({time.time() - t0:.0f}s)")

    preds = []
    for part in sorted(PROCESSED.glob("part-*.parquet")):
        df = pd.read_parquet(part, columns=COLUMNS, filters=[("split", "==", args.eval_split)])
        if df.empty:
            continue
        ev = build(df, lexical=False)
        z, _ = one_hot(design(ev["X"], ev["strata"]), cat_cols, columns)
        preds.append(predictions_frame(ev, sw_model.predict_proba(z)[:, 1], threshold, dur_model.predict_proba(z)))
    d = pd.concat(preds, ignore_index=True)
    res = evaluate(d.strata.to_numpy(), d.y_sw.to_numpy(), d.p_switch.to_numpy(np.float64), d.y_dur.to_numpy(),
                   d[["p_dur_0", "p_dur_1", "p_dur_2"]].to_numpy().argmax(1), threshold=threshold)
    config = {"seed": args.seed, "train_per_strata": "all", "eval_split": args.eval_split, "model": "logreg",
              "threshold": threshold, "train_positions": n_positions, "distinct_training_rows": len(rows),
              "eval_positions": int(len(d)), "features": FEATURE_NAMES + ["strata", "strata_x_lang"]}
    save(f"logreg_full_{args.eval_split}_seed{args.seed}", config, res, d, add_predictions=False)
    print("logreg (all training data):", summary(res))
    print(res[0][["sw_precision", "sw_recall", "sw_f1", "sw_pr_auc", "dur_macro_f1"]].round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
