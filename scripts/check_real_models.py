"""Week 7 check: the causal dual-head model with the REAL pretrained backbones.

The unit tests (tests/test_model.py) prove causality on tiny random models. This script repeats
the key checks with the pretrained XLM-R and XGLM on real validation sentences:

1. No lookahead: replacing every token after a prediction point leaves all outputs up to that
   point unchanged (within numerical tolerance), while outputs after it do change.
2. Negative control (XLM-R only): the same backbone WITHOUT the causal mask fails check 1,
   which shows the check can detect a leak.
3. Padding: a padded batch gives the same outputs as each sentence alone.
4. Learning: a few optimizer steps on a fixed batch lower the multitask loss. To fit a laptop,
   only the two heads and the top layers are trained; gradient flow to the whole backbone is
   covered by the unit tests.

Memory: XGLM is loaded in bfloat16 by default (about 1.2 GB instead of 2.3 GB).

Run: python -m scripts.check_real_models [--models xlmr xglm] [--steps 30]
Writes: results/model_checks/<model>.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")  # data from the local cache; model weights may download

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from src.dataset import SwitchDataset, make_collate  # noqa: E402
from src.labels import IGNORE  # noqa: E402
from src.model import SwitchPredictor, causal_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "sentences"
OUT = ROOT / "results" / "model_checks"
MODELS = {"xlmr": "FacebookAI/xlm-roberta-base", "xglm": "facebook/xglm-564M"}
STRATA = ["Spanish-English", "Cantonese-English", "Hindi-English (romanized)", "Russian-English",
          "Korean-English", "German-French", "Arabic-English", "Japanese-English"]


def sample_sentences(n_per: int, seed: int) -> pd.DataFrame:
    cols = ["pair", "strata", "text", "starts", "ends", "y_sw", "y_dur", "n_tokens"]
    df = pd.read_parquet(PROCESSED, columns=cols, filters=[("split", "==", "val"), ("strata", "in", STRATA),
                                                           ("n_tokens", ">", 6), ("n_tokens", "<", 40)])
    return df.sample(frac=1, random_state=seed).groupby("strata").head(n_per).reset_index(drop=True)


@torch.no_grad()
def outputs(model, ids, mask):
    res = model(ids, mask)
    return torch.cat([res.sw_logits, res.dur_logits], dim=-1).float()


@torch.no_grad()
def lookahead_check(model, batch, tok, seed: int) -> dict:
    """For each sentence, cut at a middle prediction point and replace everything after it."""
    gen = torch.Generator().manual_seed(seed)
    specials = set(tok.all_special_ids)
    worst_before, min_after, n = 0.0, float("inf"), 0
    for b in range(batch["input_ids"].shape[0]):
        m = batch["attention_mask"][b].bool()
        ids = batch["input_ids"][b][m].unsqueeze(0)
        points = (batch["sw_labels"][b][m] != IGNORE).nonzero().flatten()
        if len(points) < 2:
            continue
        k = int(points[len(points) // 2])
        if k >= ids.shape[1] - 2:
            continue
        changed = ids.clone()
        tail = ids.shape[1] - (k + 1) - 1  # keep the final special token in place
        repl = torch.randint(1000, tok.vocab_size if hasattr(tok, "vocab_size") else 50000, (tail,), generator=gen)
        repl = torch.tensor([r if r not in specials else 1001 for r in repl.tolist()])
        changed[0, k + 1:k + 1 + tail] = repl
        a = outputs(model, ids, torch.ones_like(ids))
        c = outputs(model, changed, torch.ones_like(changed))
        worst_before = max(worst_before, float((a[0, :k + 1] - c[0, :k + 1]).abs().max()))
        min_after = min(min_after, float((a[0, k + 1:k + 1 + tail] - c[0, k + 1:k + 1 + tail]).abs().max()))
        n += 1
    return {"sentences": n, "max_change_up_to_t": worst_before, "min_change_after_t": min_after}


@torch.no_grad()
def padding_check(model, batch) -> float:
    full = outputs(model, batch["input_ids"], batch["attention_mask"])
    worst = 0.0
    for b in range(batch["input_ids"].shape[0]):
        m = batch["attention_mask"][b].bool()
        ids = batch["input_ids"][b][m].unsqueeze(0)
        alone = outputs(model, ids, torch.ones_like(ids))
        worst = max(worst, float((full[b][m] - alone[0]).abs().max()))
    return worst


def learning_check(model, batch, steps: int, top_layers: int) -> list[float]:
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    layers = getattr(getattr(model.backbone, "encoder", None), "layer", None) or getattr(model.backbone, "layers")
    trainable = list(model.sw_head.parameters()) + list(model.dur_head.parameters())
    for layer in list(layers)[-top_layers:]:
        for p in layer.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    opt = torch.optim.AdamW(trainable, lr=5e-4)
    model.train()
    losses = []
    for _ in range(steps):
        res = model(batch["input_ids"], batch["attention_mask"], batch["sw_labels"], batch["dur_labels"])
        res.loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(round(res.loss.item(), 4))
    model.eval()
    return losses


def run(key: str, args) -> dict:
    name = MODELS[key]
    t0 = time.time()
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(name)
    dtype = torch.bfloat16 if (key == "xglm" and not args.fp32_xglm) else torch.float32
    model = SwitchPredictor.from_pretrained(name, dtype=dtype, dropout=0.0)
    model.eval()
    df = sample_sentences(args.per_strata, args.seed)
    items = [SwitchDataset(df, tok)[i] for i in range(len(df))]
    batch = make_collate(tok.pad_token_id)(items)
    report = {"model": name, "dtype": str(dtype), "sentences": len(df), "strata": sorted(df.strata.unique())}
    print(f"[{key}] loaded in {time.time() - t0:.0f}s, {len(df)} sentences", flush=True)

    report["lookahead"] = lookahead_check(model, batch, tok, args.seed)
    print(f"[{key}] lookahead: {report['lookahead']}", flush=True)
    report["padding_max_diff"] = padding_check(model, batch)
    print(f"[{key}] padding max diff: {report['padding_max_diff']:.2e}", flush=True)

    if key == "xlmr":
        bidir = SwitchPredictor(AutoModel.from_pretrained(name), dropout=0.0)
        bidir.sw_head.load_state_dict(model.sw_head.state_dict())
        bidir.dur_head.load_state_dict(model.dur_head.state_dict())
        bidir.eval()
        report["negative_control_bidirectional"] = lookahead_check(bidir, batch, tok, args.seed)
        print(f"[{key}] negative control (no causal mask): {report['negative_control_bidirectional']}", flush=True)
        del bidir

    small = {k: (v[: args.learn_batch] if hasattr(v, "shape") else v[: args.learn_batch]) for k, v in batch.items()}
    report["learning_losses"] = learning_check(model, small, args.steps, args.top_layers)
    l = report["learning_losses"]
    print(f"[{key}] loss {l[0]:.3f} -> {l[-1]:.3f} over {len(l)} steps", flush=True)
    report["elapsed_s"] = round(time.time() - t0)

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    report["passed"] = {
        "no_lookahead": report["lookahead"]["max_change_up_to_t"] <= tol and report["lookahead"]["min_change_after_t"] > tol,
        "padding": report["padding_max_diff"] <= tol,
        "learning": l[-1] < 0.7 * l[0],
    }
    if key == "xlmr":
        report["passed"]["negative_control_detects_leak"] = report["negative_control_bidirectional"]["max_change_up_to_t"] > 1e-2
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["xlmr", "xglm"], choices=list(MODELS))
    ap.add_argument("--per-strata", type=int, default=2)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--learn-batch", type=int, default=8)
    ap.add_argument("--top-layers", type=int, default=2)
    ap.add_argument("--fp32-xglm", action="store_true", help="load XGLM in float32 (needs about 2.3 GB of RAM)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for key in args.models:
        report = run(key, args)
        (OUT / f"{key}.json").write_text(json.dumps(report, indent=2))
        print(f"[{key}] PASSED: {report['passed']}", flush=True)
        del report
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()
