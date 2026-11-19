"""Week 13 demo data: real validation sentences with XGLM's word-by-word predictions.

For each of the 16 strata, picks one sentence where XGLM (majority of its 3 seeds, runs re-scored
after the week 12 alignment fix) gets every switch decision right and one where it makes at least
one mistake, among sentences of 8 to 22 tokens with at least one switch. For every word it stores
the text piece, its language, the true targets and XGLM's predictions (mean switch probability over
the seeds, majority decision, mean duration probabilities). Words a run could not score are null.

Run:    python -m scripts.export_demo_data [--seed 7]
Output: demo/demo_sentences.json (read by demo/index.html)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_errors import groups
from scripts.compare import position_key

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "sentences"
OUT = ROOT / "demo" / "demo_sentences.json"
DUR = ["1-2", "3-6", "7+"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    runs = groups("_align2")["xglm"]
    cols = ["row_id", "sent_idx", "word_pos", "p_switch", "sw_pred", "p_dur_0", "p_dur_1", "p_dur_2"]
    preds = []
    for r in runs:
        d = pd.read_parquet(ROOT / "results" / "runs" / r / "predictions.parquet", columns=cols)
        preds.append(d.assign(key=position_key(d)).set_index("key"))
    thresholds = [json.loads((ROOT / "results" / "runs" / r / "config.json").read_text())["threshold"] for r in runs]
    keys = preds[0].index
    p = sum(d.p_switch.reindex(keys).astype(float) for d in preds) / len(preds)
    votes = sum(d.sw_pred.reindex(keys).fillna(0).astype(int) for d in preds)
    pdur = sum(d[["p_dur_0", "p_dur_1", "p_dur_2"]].reindex(keys).astype(float) for d in preds) / len(preds)
    xg = pd.DataFrame({"p": p, "pred": (votes >= 2).astype(int)}).join(pdur)
    xg["sent"] = keys // 1000
    xg["t"] = keys % 1000

    cols = ["row_id", "sent_idx", "strata", "pair", "text", "starts", "ends", "langs", "y_sw", "y_dur",
            "n_tokens", "first_language", "second_language"]
    s = pd.read_parquet(PROCESSED, columns=cols, filters=[("split", "==", "val"), ("n_tokens", ">=", 8),
                                                         ("n_tokens", "<=", 22)])
    s = s[[1 in list(y) for y in s.y_sw]]
    s["sent"] = s.row_id.astype(np.int64) * 1000 + s.sent_idx
    by_sent = {k: g for k, g in xg.groupby("sent")}

    out = []
    for st, g in s.groupby("strata"):
        good, bad = [], []
        for r in g.itertuples():
            pr = by_sent.get(r.sent)
            if pr is None:
                continue
            pr = pr.set_index("t")
            y = list(r.y_sw)
            targets = [t for t in range(len(y)) if y[t] != -1]
            if not all(t in pr.index for t in targets):
                continue  # keep sentences where every word was scored
            correct = all(int(pr.pred[t]) == y[t] for t in targets)
            (good if correct else bad).append((r, pr))
        for label, pool in (("all switches right", good), ("with a mistake", bad)):
            if not pool:
                continue
            r, pr = pool[int(rng.integers(len(pool)))]
            words = []
            for t in range(len(r.starts)):
                end = r.starts[t + 1] if t + 1 < len(r.starts) else len(r.text)
                w = {"text": r.text[r.starts[t]:end], "lang": "L2" if r.langs[t] == r.second_language else "L1",
                     "y_sw": int(r.y_sw[t]), "y_dur": DUR[int(r.y_dur[t])] if r.y_dur[t] >= 0 else None}
                if t in pr.index:
                    w.update({"p": round(float(pr.p[t]), 3), "pred": int(pr.pred[t]),
                              "p_dur": [round(float(pr[f"p_dur_{c}"][t]), 3) for c in range(3)]})
                words.append(w)
            out.append({"strata": st, "label": label, "l1": r.first_language, "l2": r.second_language, "words": words})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = {"model": "XGLM-564M (mean of 3 seeds, majority decision)", "split": "validation",
            "threshold": round(float(np.mean(thresholds)), 3), "duration_classes": DUR, "sentences": out}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(out)} sentences -> {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
