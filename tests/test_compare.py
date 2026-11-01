"""scripts/compare.py on synthetic runs: shared positions, metrics from counts, paired differences."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scripts.compare import compare, count_table, metrics_from_counts


def fake_run(tmp_path, name, keep, flip, seed):
    """Predictions for 2 strata x 30 conversations x 2 sentences x 6 words; `flip` = share of wrong switch calls."""
    rng = np.random.default_rng(0)  # same labels for every run
    rows = []
    for s in ("A-English", "B-English"):
        for conv in range(30):
            for sent in range(2):
                for w in range(6):
                    y = int(rng.random() < 0.3)
                    rows.append((conv + (1000 if s.startswith("B") else 0), sent, w, s, y, int(rng.integers(0, 3)) if y else -1))
    d = pd.DataFrame(rows, columns=["row_id", "sent_idx", "word_pos", "strata", "y_sw", "y_dur"])
    r = np.random.default_rng(seed)
    wrong = r.random(len(d)) < flip
    d["sw_pred"] = np.where(wrong, 1 - d.y_sw, d.y_sw)
    d["p_switch"] = np.clip(d.sw_pred * 0.8 + r.random(len(d)) * 0.2, 0, 1)
    d["dur_pred"] = np.where(r.random(len(d)) < 0.7, d.y_dur.clip(lower=0), r.integers(0, 3, len(d)))
    d = d[keep(d)]
    (tmp_path / name).mkdir()
    d.to_parquet(tmp_path / name / "predictions.parquet", index=False)


def test_counts_reproduce_sklearn_metrics():
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    yd, pdur = np.where(y == 1, rng.integers(0, 3, 500), -1), rng.integers(0, 3, 500)
    f1, dur = metrics_from_counts(count_table(y, p, yd, pdur).sum(0))
    m = y == 1
    assert np.isclose(f1, f1_score(y, p))
    assert np.isclose(dur, f1_score(yd[m], pdur[m], average="macro"))


def test_only_shared_positions_and_identical_runs_differ_by_zero(tmp_path):
    fake_run(tmp_path, "good_seed13", lambda d: d.word_pos < 6, flip=0.1, seed=1)
    fake_run(tmp_path, "good_seed14", lambda d: d.word_pos < 6, flip=0.1, seed=1)        # identical predictions
    fake_run(tmp_path, "bad_seed13", lambda d: d.word_pos != 0, flip=0.4, seed=2)        # skips word 0 everywhere
    res = compare(["good_seed13", "good_seed14", "bad_seed13"], n_boot=200, runs_dir=tmp_path)

    cov = res["coverage"]
    assert (cov.shared_positions == 2 * 30 * 2 * 5).all()                               # word 0 dropped for all runs
    ov = res["overall"]
    assert ov.loc["good", "seeds"] == 2 and ov.loc["bad", "seeds"] == 1
    assert ov.loc["good", "macro_sw_f1_seed_sd"] == 0                                    # identical seeds
    lo, hi = ov.loc["good", "macro_sw_f1_ci_lo"], ov.loc["good", "macro_sw_f1_ci_hi"]
    assert lo <= ov.loc["good", "macro_sw_f1"] <= hi
    pair = res["paired"].iloc[0]
    assert pair.diff_macro_sw_f1 > 0 and pair.diff_macro_sw_f1_ci_lo > 0                # good is clearly better
    assert pair.a_better_sw_f1_in_strata == 2
    ps = res["paired_strata"]
    assert len(ps) == 1 * 2                                                             # 1 group pair x 2 strata
    gb = ps[(ps.group_a == "good") & (ps.group_b == "bad")]
    assert (gb.diff_sw_f1_ci_lo <= gb.diff_sw_f1).all() and (gb.diff_sw_f1 <= gb.diff_sw_f1_ci_hi).all()

    # the same predictions under another group name: the paired difference is exactly 0, interval included
    fake_run(tmp_path, "twin_seed13", lambda d: d.word_pos < 6, flip=0.1, seed=1)
    twin = compare(["good_seed13", "twin_seed13"], n_boot=50, runs_dir=tmp_path)["paired"].iloc[0]
    assert twin.diff_macro_sw_f1 == twin.diff_macro_sw_f1_ci_lo == twin.diff_macro_sw_f1_ci_hi == 0
    assert twin.diff_macro_dur_macro_f1_ci_lo == twin.diff_macro_dur_macro_f1_ci_hi == 0


def test_end_to_end_counts_unscored_switches_as_misses(tmp_path):
    fake_run(tmp_path, "full_seed13", lambda d: d.word_pos < 6, flip=0.0, seed=1)      # perfect, scores all
    fake_run(tmp_path, "gappy_seed13", lambda d: d.word_pos != 0, flip=0.0, seed=1)    # perfect where it scores
    shared = compare(["full_seed13", "gappy_seed13"], n_boot=20, runs_dir=tmp_path)["overall"]
    e2e = compare(["full_seed13", "gappy_seed13"], n_boot=20, runs_dir=tmp_path, end_to_end=True)
    assert shared.loc["gappy", "macro_sw_f1"] == 1.0                                    # flawless on shared positions
    assert e2e["overall"].loc["full", "macro_sw_f1"] == 1.0
    assert e2e["overall"].loc["gappy", "macro_sw_f1"] < 1.0                             # but misses word-0 switches
    assert (e2e["coverage"].loc["gappy_seed13", "positions"] == 2 * 30 * 2 * 5)         # coverage shows what it scored
