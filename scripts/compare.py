"""Compare runs fairly: same positions, mean over seeds, bootstrap confidence intervals.

1. Shared positions. Each model can score a different set of positions (the transformers lose
   positions where a subword spans two words, mostly in Chinese-character text), so all runs
   are scored only on the positions that EVERY run scored, keyed by (row_id, sent_idx, word_pos).
   The labels must agree on every shared position.
   --end-to-end instead scores every run on ALL positions of the first run (a baseline, which
   scores everything): a position a model cannot score counts as "no switch predicted". This is
   what a streaming system would do, and it charges each tokenizer for the switches it cannot see.
2. Groups. Runs that differ only by seed (name ending in _seed<N>) form one group; a group's
   score is the mean over its seeds, and the seed standard deviation is reported too.
3. Bootstrap. 95% intervals come from resampling conversations (row_id, the unit the splits
   were made by) with replacement within each stratum, B times. Sentences of one conversation
   are not independent, so resampling them one by one would give intervals that are too narrow.
   Paired differences between groups use the same resamples, so the shared variation cancels.

Switch metrics use each run's own threshold (the sw_pred column). Duration macro-F1 is scored
on the true switch points. PR-AUC is reported as a point estimate (no bootstrap).

Run:  python -m scripts.compare --name week10 --runs logreg_val_seed13 lexical_val_seed13 xlmr_..._seed13 ...
Output: results/comparisons/<name>/ (config, coverage, overall, per_strata, paired)
"""

from __future__ import annotations

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "comparisons"
IGNORE = -1


def group_of(run: str) -> str:
    return re.sub(r"_seed\d+$", "", run)


def position_key(d: pd.DataFrame) -> np.ndarray:
    assert d.sent_idx.max() < 1000 and d.word_pos.max() < 1000, "key packing assumes < 1000 sentences/words per row"
    return d.row_id.to_numpy(np.int64) * 1_000_000 + d.sent_idx.to_numpy(np.int64) * 1000 + d.word_pos.to_numpy(np.int64)


def load(run: str, runs_dir: Path = RUNS) -> pd.DataFrame:
    cols = ["row_id", "sent_idx", "word_pos", "strata", "y_sw", "sw_pred", "p_switch", "y_dur", "dur_pred"]
    d = pd.read_parquet(runs_dir / run / "predictions.parquet", columns=cols)
    d["key"] = position_key(d)
    d["strata"] = d.strata.astype("category")  # 16 names repeated ~1.8M times: keep them compact
    d = d.astype({"y_sw": "int8", "sw_pred": "int8", "y_dur": "int8", "dur_pred": "int8", "p_switch": "float32"})
    return d.drop(columns=["sent_idx", "word_pos"]).sort_values("key", ignore_index=True)


def count_table(y_sw, sw_pred, y_dur, dur_pred) -> np.ndarray:
    """Per-position counts whose sums give every metric: TP, FP, FN, then the 3x3 duration confusion."""
    out = np.zeros((len(y_sw), 12), np.int32)
    out[:, 0] = (y_sw == 1) & (sw_pred == 1)
    out[:, 1] = (y_sw == 0) & (sw_pred == 1)
    out[:, 2] = (y_sw == 1) & (sw_pred == 0)
    scored = (y_sw == 1) & (y_dur != IGNORE)
    for t in range(3):
        for p in range(3):
            out[:, 3 + 3 * t + p] = scored & (y_dur == t) & (dur_pred == p)
    return out


def metrics_from_counts(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Switch F1 and duration macro-F1 from summed counts (last axis = the 12 counts)."""
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        cm = c[..., 3:].reshape(*c.shape[:-1], 3, 3)
        diag = np.diagonal(cm, axis1=-2, axis2=-1)
        denom = cm.sum(-1) + cm.sum(-2)
        per_class = np.where(denom > 0, 2 * diag / denom, 0.0)
    return f1, per_class.mean(-1)


def fill_missing(d: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """End-to-end view: a position the model cannot score counts as 'no switch' (and no duration)."""
    extra = np.setdiff1d(d.key.to_numpy(), base.key.to_numpy())
    assert len(extra) == 0, f"{len(extra)} positions are not in the first run: list a run that scores everything first"
    out = base[["key", "strata", "row_id", "y_sw", "y_dur"]].merge(d[["key", "sw_pred", "p_switch", "dur_pred"]],
                                                                 on="key", how="left")
    return out.fillna({"sw_pred": 0, "p_switch": 0.0, "dur_pred": -9}).astype(
        {"sw_pred": "int8", "dur_pred": "int8", "p_switch": "float32"})


def compare(runs: list[str], n_boot: int = 1000, seed: int = 0, runs_dir: Path = RUNS,
            end_to_end: bool = False) -> dict[str, pd.DataFrame]:
    data = {r: load(r, runs_dir) for r in runs}
    coverage = pd.DataFrame({r: {"positions": len(d), "switch_points": int((d.y_sw == 1).sum())} for r, d in data.items()}).T
    if end_to_end:  # score every run on all positions of the first run, unscored ones as misses
        base = data[runs[0]]
        data = {r: (d if r == runs[0] else fill_missing(d, base)) for r, d in data.items()}
    shared = data[runs[0]].key.to_numpy()
    for r in runs[1:]:
        shared = np.intersect1d(shared, data[r].key.to_numpy(), assume_unique=True)
    coverage["shared_positions"] = len(shared)

    ref = data[runs[0]]
    ref = ref[ref.key.isin(shared)].reset_index(drop=True)
    strata = ref.strata.to_numpy()
    coverage["shared_switch_points"] = int((ref.y_sw == 1).sum())
    counts, pr_auc = {}, {}
    for r, d in data.items():
        d = d[d.key.isin(shared)].reset_index(drop=True)
        assert (d.key.to_numpy() == ref.key.to_numpy()).all()
        assert (d.y_sw.to_numpy() == ref.y_sw.to_numpy()).all() and (d.y_dur.to_numpy() == ref.y_dur.to_numpy()).all(), \
            f"{r}: labels differ from {runs[0]} on shared positions"
        counts[r] = count_table(d.y_sw.to_numpy(), d.sw_pred.to_numpy(), d.y_dur.to_numpy(), d.dur_pred.to_numpy())
        pr_auc[r] = {s: average_precision_score(d.y_sw[strata == s], d.p_switch[strata == s]) for s in np.unique(strata)}
    del data

    # Sum counts per conversation (row_id) within each stratum: the resampling unit.
    names = sorted(np.unique(strata))
    stacked = np.stack([counts[r] for r in runs], axis=1)  # positions x runs x 12
    rows = ref.key.to_numpy() // 1_000_000
    rng = np.random.default_rng(seed)
    point = np.zeros((len(names), len(runs), 12))
    boot = np.zeros((n_boot, len(names), len(runs), 12))
    for i, s in enumerate(names):
        m = strata == s
        conv, inv = np.unique(rows[m], return_inverse=True)
        per_conv = np.zeros((len(conv), len(runs) * 12))
        np.add.at(per_conv, inv, stacked[m].reshape(m.sum(), -1))
        point[i] = per_conv.sum(0).reshape(len(runs), 12)
        w = rng.multinomial(len(conv), np.full(len(conv), 1 / len(conv)), size=n_boot)
        boot[:, i] = (w @ per_conv).reshape(n_boot, len(runs), 12)

    f1_pt, dur_pt = metrics_from_counts(point)    # strata x runs
    f1_bt, dur_bt = metrics_from_counts(boot)     # B x strata x runs
    groups = list(dict.fromkeys(group_of(r) for r in runs))
    idx = {g: [j for j, r in enumerate(runs) if group_of(r) == g] for g in groups}

    def summarize(pt, bt):  # pt: strata x runs, bt: B x strata x runs -> per group dict of arrays
        out = {}
        for g, j in idx.items():
            out[g] = {"strata_pt": pt[:, j].mean(1), "strata_bt": bt[:, :, j].mean(2),
                      "macro_runs": pt[:, j].mean(0)}  # macro per seed, for the seed spread
        return out

    sw, du = summarize(f1_pt, f1_bt), summarize(dur_pt, dur_bt)
    lo, hi = 2.5, 97.5
    overall, per_strata = [], []
    for g in groups:
        rec = {"group": g, "seeds": len(idx[g])}
        for name, s in (("sw_f1", sw[g]), ("dur_macro_f1", du[g])):
            macro_bt = s["strata_bt"].mean(1)
            rec[f"macro_{name}"] = s["strata_pt"].mean()
            rec[f"macro_{name}_ci_lo"], rec[f"macro_{name}_ci_hi"] = np.percentile(macro_bt, [lo, hi])
            rec[f"macro_{name}_seed_sd"] = s["macro_runs"].std(ddof=1) if len(idx[g]) > 1 else np.nan
        sig_bt = sw[g]["strata_bt"].std(1)
        rec["sigma_sw_f1"] = sw[g]["strata_pt"].std()
        rec["sigma_sw_f1_ci_lo"], rec["sigma_sw_f1_ci_hi"] = np.percentile(sig_bt, [lo, hi])
        rec["macro_sw_pr_auc"] = np.mean([np.mean([pr_auc[runs[j]][s] for s in names]) for j in idx[g]])
        overall.append(rec)
        for i, s in enumerate(names):
            per_strata.append({"group": g, "strata": s,
                               "sw_f1": sw[g]["strata_pt"][i],
                               "sw_f1_ci_lo": np.percentile(sw[g]["strata_bt"][:, i], lo),
                               "sw_f1_ci_hi": np.percentile(sw[g]["strata_bt"][:, i], hi),
                               "sw_pr_auc": np.mean([pr_auc[runs[j]][s] for j in idx[g]]),
                               "dur_macro_f1": du[g]["strata_pt"][i],
                               "dur_macro_f1_ci_lo": np.percentile(du[g]["strata_bt"][:, i], lo),
                               "dur_macro_f1_ci_hi": np.percentile(du[g]["strata_bt"][:, i], hi)})

    paired = []
    for a, b in combinations(groups, 2):
        rec = {"group_a": a, "group_b": b}
        for name, s in (("sw_f1", sw), ("dur_macro_f1", du)):
            diff_bt = s[a]["strata_bt"].mean(1) - s[b]["strata_bt"].mean(1)
            rec[f"diff_macro_{name}"] = s[a]["strata_pt"].mean() - s[b]["strata_pt"].mean()
            rec[f"diff_macro_{name}_ci_lo"], rec[f"diff_macro_{name}_ci_hi"] = np.percentile(diff_bt, [lo, hi])
            rec[f"a_better_{name}_in_strata"] = int((s[a]["strata_pt"] > s[b]["strata_pt"]).sum())
        paired.append(rec)

    paired_strata = []  # the same paired differences within each stratum
    for a, b in combinations(groups, 2):
        for i, st in enumerate(names):
            rec = {"group_a": a, "group_b": b, "strata": st}
            for name, s in (("sw_f1", sw), ("dur_macro_f1", du)):
                diff_bt = s[a]["strata_bt"][:, i] - s[b]["strata_bt"][:, i]
                rec[f"diff_{name}"] = s[a]["strata_pt"][i] - s[b]["strata_pt"][i]
                rec[f"diff_{name}_ci_lo"], rec[f"diff_{name}_ci_hi"] = np.percentile(diff_bt, [lo, hi])
            paired_strata.append(rec)
    return {"coverage": coverage, "overall": pd.DataFrame(overall).set_index("group"),
            "per_strata": pd.DataFrame(per_strata), "paired": pd.DataFrame(paired),
            "paired_strata": pd.DataFrame(paired_strata)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="output folder under results/comparisons/")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--end-to-end", action="store_true",
                    help="score all positions of the first run; positions a model cannot score count as misses")
    args = ap.parse_args()
    out = OUT / args.name
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --name instead of overwriting results")
    res = compare(args.runs, args.n_boot, args.seed, end_to_end=args.end_to_end)
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    for k, df in res.items():
        df.round(4).to_csv(out / f"{k}.csv", index=k in ("coverage", "overall"))
    pd.set_option("display.width", 200)
    print(res["coverage"].to_string(), "\n")
    cols = ["seeds", "macro_sw_f1", "macro_sw_f1_ci_lo", "macro_sw_f1_ci_hi", "macro_sw_f1_seed_sd", "macro_sw_pr_auc",
            "sigma_sw_f1", "macro_dur_macro_f1", "macro_dur_macro_f1_ci_lo", "macro_dur_macro_f1_ci_hi"]
    print(res["overall"][cols].round(3).to_string(), "\n")
    print(res["paired"].round(3).to_string())
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
