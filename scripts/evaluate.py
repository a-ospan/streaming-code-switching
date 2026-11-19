"""Score a finished training run on a split, without retraining or retuning anything.

Loads checkpoints/<run>/model.pt and the run's config (backbone, max length, and the switch
threshold chosen on TRAINING data during that run), then predicts every position of the split.
Used once for the test split, after all modeling choices were fixed on validation.

Check first: --split val must reproduce the run's saved validation metrics (up to GPU
rounding); only then score --split test.

Run:    python -m scripts.evaluate --run xglm_lamdur0.5_s20000_seed13 --split test [--fp16] [--tag _align2]
Output: results/runs/<run with _seed replaced by _<split>_seed>/ (metrics + predictions.parquet),
        e.g. xglm_lamdur0.5_s20000_test_seed13, so the seeds still group in scripts/compare.py.
--tag adds a label after the split (xglm_lamdur0.5_s20000_test_align2_seed13), to re-score the same
weights after an evaluation change without overwriting the earlier results.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

from scripts.train import CHECKPOINTS, RUNS, load_split, predict  # noqa: E402
from src.dataset import SwitchDataset, make_collate  # noqa: E402
from src.metrics import evaluate, save_run  # noqa: E402
from src.model import SwitchPredictor  # noqa: E402


def output_name(run: str, split: str, tag: str = "") -> str:
    assert re.search(r"_seed\d+$", run), f"{run}: expected a name ending in _seed<N>"
    return re.sub(r"_seed(\d+)$", rf"_{split}{tag}_seed\1", run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--fp16", action="store_true", help="half-precision inference on CUDA")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--tag", default="", help="label for a re-scoring, e.g. _align2 (letters, digits, _)")
    args = ap.parse_args()
    t0 = time.time()
    src = json.loads((RUNS / args.run / "config.json").read_text())
    assert re.fullmatch(r"[A-Za-z0-9_]*", args.tag), "tag: letters, digits and _ only"
    out_dir = RUNS / output_name(args.run, args.split, args.tag)
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; results are never overwritten")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(src["model"])
    model = SwitchPredictor.from_config(AutoConfig.from_pretrained(src["model"]), dropout=0.0)
    state = torch.load(CHECKPOINTS / args.run / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    df = load_split(args.split, None, src["seed"])
    loader = DataLoader(SwitchDataset(df, tok, src["max_length"]), batch_size=args.batch_size,
                        collate_fn=make_collate(tok.pad_token_id), num_workers=args.num_workers)
    with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16 and device == "cuda"):
        ev = predict(model, loader, device)
    threshold = src["threshold"]  # from the training data of that run, never tuned on this split
    table, overall, cm = evaluate(ev["strata"], ev["y_sw"], ev["p_switch"], ev["y_dur"], ev["dur_pred"], threshold)

    config = {"source_run": args.run, "eval_split": args.split, "tag": args.tag, "model": src["model"], "seed": src["seed"],
              "threshold": threshold, "max_length": src["max_length"], "fp16": args.fp16, "device": device,
              "eval_sentences": len(df), "elapsed_s": round(time.time() - t0)}
    save_run(out_dir, config, table, overall, cm)
    preds = pd.DataFrame(ev).assign(sw_pred=lambda d: (d.p_switch >= threshold).astype(np.int8))
    preds.to_parquet(out_dir / "predictions.parquet", index=False)

    if args.split == "val" and not args.tag:  # the check: must match what the training run saved for validation
        saved = json.loads((RUNS / args.run / "overall.json").read_text())
        worst = max(abs(overall[k] - saved[k]) for k in ("macro_sw_f1", "macro_sw_pr_auc", "macro_dur_macro_f1"))
        print(f"largest difference from the saved validation metrics: {worst:.5f}")
        print("CHECK PASSED" if worst <= 0.002 else "CHECK FAILED: do not score the test split")
    print({k: round(v, 3) for k, v in overall.items() if k.startswith("macro") or k.startswith("sigma")})
    print(f"saved {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
