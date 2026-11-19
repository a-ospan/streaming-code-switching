"""Simple baselines that every transformer must beat.

majority:  predicts "no switch" everywhere (switch probability = training switch rate) and
           the most frequent duration class.
logreg:    logistic regression on the prefix-only features in src/features.py, one model for
           y_sw and one multinomial model for y_dur (trained on true switch points).
lexical:   the same model plus the identity of the last 1-2 words (word t, word t-1 and the
           pair, see src/features.lexical_features), kept if seen at least --min-count times
           in the training sample. Sparse, so it is fitted on a sparse design matrix.
The decision threshold for y_sw is chosen on the training sample, not on the evaluated
split. Models are fitted with PyTorch (L-BFGS, L2 penalty) because Windows Application
Control blocks scikit-learn's compiled linear_model module on this machine.

Training uses an equal number of sentences per stratum (so Cantonese does not dominate).
Every run also writes predictions.parquet (one row per evaluated position, keyed by
row_id, sent_idx, word_pos, as in scripts/train.py) for the comparisons in scripts/compare.py.

Run: python -m scripts.baselines [--models majority logreg lexical] [--train-per-strata 3000]
     [--eval-split val] [--seed 13] [--add-predictions]
--add-predictions: for a run folder that already exists, refit, check that the metrics
     reproduce the saved ones exactly, and add the missing predictions.parquet (nothing is overwritten).
Output: results/runs/<baseline>_<eval split>_seed<seed>/
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from src.features import CATEGORICAL, FEATURE_NAMES, as_array, lexical_features, sentence_features
from src.labels import IGNORE
from src.metrics import best_threshold, evaluate, save_run
from src.tokens import char_script

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "sentences"
RUNS = ROOT / "results" / "runs"
COLUMNS = ["row_id", "sent_idx", "strata", "split", "first_language", "second_language", "text", "starts", "ends",
           "tokens", "langs", "lid_source", "y_sw", "y_dur"]


def build(df: pd.DataFrame, lexical: bool = True) -> dict[str, np.ndarray | list]:
    """Features, keys and labels over all target positions of the given sentences
    (lexical=False skips the word features, which only the lexical baseline uses)."""
    X, out = [], {k: [] for k in ("row_id", "sent_idx", "word_pos", "strata", "y_sw", "y_dur", "lex")}
    for r in df.itertuples(index=False):
        y_sw, y_dur, tokens = list(r.y_sw), list(r.y_dur), list(r.tokens)
        scripts = [char_script(tok[0]) or "other" for tok in tokens]
        rows = sentence_features(r.text, list(r.starts), list(r.ends), scripts, list(r.langs), list(r.lid_source),
                                 y_sw, r.first_language, r.second_language)
        X.extend(rows)
        targets = [t for t in range(len(y_sw)) if y_sw[t] != IGNORE]
        assert len(targets) == len(rows)
        for t in targets:
            out["row_id"].append(r.row_id)
            out["sent_idx"].append(r.sent_idx)
            out["word_pos"].append(t)
            out["strata"].append(r.strata)
            out["y_sw"].append(y_sw[t])
            out["y_dur"].append(y_dur[t])
            if lexical:
                out["lex"].append(lexical_features(tokens, t))
    data = {k: (v if k == "lex" else np.array(v)) for k, v in out.items()}
    data["X"] = as_array(X)
    return data


def design(X: np.ndarray, strata: np.ndarray) -> pd.DataFrame:
    """Feature table with stratum and a stratum x current-language interaction."""
    d = pd.DataFrame(X, columns=FEATURE_NAMES)
    d["strata"] = strata
    d["strata_x_lang"] = [f"{s}|{c}" for s, c in zip(strata, d.cur_is_lang2)]
    return d


def one_hot(d: pd.DataFrame, cat_cols: list[str], columns: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Dummy-encode categorical columns; reuse training `columns` so unseen levels map to all zeros."""
    z = pd.get_dummies(d[cat_cols].astype(str), dtype=np.float32)
    z = pd.concat([z, d.drop(columns=cat_cols).astype(np.float32)], axis=1)
    if columns is not None:
        z = z.reindex(columns=columns, fill_value=0.0)
    return z.to_numpy(np.float32), list(z.columns)


def lexical_matrix(lex: list[tuple[str, ...]], vocab: dict[str, int]) -> sp.csr_matrix:
    """Indicator matrix of the lexical features found in `vocab` (others are dropped)."""
    rows, cols = [], []
    for i, feats in enumerate(lex):
        for f in feats:
            j = vocab.get(f)
            if j is not None:
                rows.append(i)
                cols.append(j)
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(lex), len(vocab)))


class LogReg:
    """Multinomial logistic regression with an L2 penalty, fitted by full-batch L-BFGS."""

    def __init__(self, l2: float = 1e-4, max_iter: int = 200, seed: int = 0):
        self.l2, self.max_iter, self.seed = l2, max_iter, seed

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "LogReg":
        """sample_weight: a count per row, so identical rows can be fitted once with their count; the
        objective is then exactly the mean loss over the expanded rows."""
        torch.manual_seed(self.seed)
        X, y = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
        w = None if sample_weight is None else torch.from_numpy(np.asarray(sample_weight, dtype=np.float64)).float()
        self.n_classes = int(y.max()) + 1
        self.layer = torch.nn.Linear(X.shape[1], self.n_classes)
        opt = torch.optim.LBFGS(self.layer.parameters(), max_iter=self.max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            if w is None:
                ce = torch.nn.functional.cross_entropy(self.layer(X), y)
            else:
                ce = (torch.nn.functional.cross_entropy(self.layer(X), y, reduction="none") * w).sum() / w.sum()
            loss = ce + self.l2 * self.layer.weight.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.layer(torch.from_numpy(X)).softmax(-1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(1)


def to_torch(X: sp.csr_matrix) -> torch.Tensor:
    c = X.tocoo()
    idx = torch.from_numpy(np.vstack([c.row, c.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(c.data), c.shape).coalesce()


class SparseLogReg(LogReg):
    """The same model for a sparse design matrix (scipy CSR), starting from zero weights."""

    def fit(self, X: sp.csr_matrix, y: np.ndarray) -> "SparseLogReg":
        Xt, yt = to_torch(X), torch.from_numpy(y.astype(np.int64))
        self.n_classes = int(yt.max()) + 1
        self.W = torch.zeros(X.shape[1], self.n_classes, requires_grad=True)
        self.b = torch.zeros(self.n_classes, requires_grad=True)
        opt = torch.optim.LBFGS([self.W, self.b], max_iter=self.max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = torch.sparse.mm(Xt, self.W) + self.b
            loss = torch.nn.functional.cross_entropy(logits, yt) + self.l2 * self.W.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return self

    @torch.no_grad()
    def predict_proba(self, X: sp.csr_matrix, chunk: int = 200_000) -> np.ndarray:
        out = [(torch.sparse.mm(to_torch(X[i:i + chunk]), self.W) + self.b).softmax(-1).numpy()
               for i in range(0, X.shape[0], chunk)]
        return np.concatenate(out)


def predictions_frame(ev: dict, p_switch: np.ndarray, threshold: float, p_dur: np.ndarray) -> pd.DataFrame:
    """Same columns as scripts/train.py writes (pair omitted; strata identifies the group)."""
    d = pd.DataFrame({k: ev[k] for k in ("row_id", "sent_idx", "strata", "word_pos", "y_sw", "y_dur")})
    d["p_switch"] = p_switch.astype(np.float32)
    d["sw_pred"] = (p_switch >= threshold).astype(np.int8)
    d["dur_pred"] = p_dur.argmax(1)
    for c in range(3):
        d[f"p_dur_{c}"] = p_dur[:, c].astype(np.float32)
    return d


def save(name: str, config: dict, res: tuple, preds: pd.DataFrame, add_predictions: bool) -> None:
    run_dir = RUNS / name
    if not run_dir.exists():
        save_run(run_dir, config, *res)
    elif not add_predictions:
        raise SystemExit(f"{run_dir} exists; use --add-predictions to add predictions.parquet to it")
    else:
        saved = json.loads((run_dir / "overall.json").read_text())
        differ = [k for k, v in res[1].items() if not np.isclose(v, saved.get(k, np.nan), atol=1e-9, equal_nan=True)]
        if differ:
            raise SystemExit(f"{name}: refit does not reproduce the saved metrics ({differ}); nothing written")
        print(f"{name}: refit reproduces the saved metrics")
    path = run_dir / "predictions.parquet"
    if path.exists():
        print(f"{path} exists: kept")
    else:
        preds.to_parquet(path, index=False)
        print(f"wrote {path} ({len(preds):,} rows)")


def summary(res: tuple) -> dict:
    return {k: round(v, 3) for k, v in res[1].items() if k.startswith("macro") or k.startswith("sigma")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["majority", "logreg"], choices=["majority", "logreg", "lexical"])
    ap.add_argument("--train-per-strata", type=int, default=3000, help="training sentences per stratum")
    ap.add_argument("--min-count", type=int, default=5, help="lexical: keep word features seen this often in training")
    ap.add_argument("--eval-split", default="val", choices=["val", "test"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--add-predictions", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    # Read only what is needed: the 8 GB laptop cannot hold all token lists at once.
    keys = pd.read_parquet(PROCESSED, columns=["row_id", "sent_idx", "strata"], filters=[("split", "==", "train")])
    picked = keys.groupby("strata").sample(args.train_per_strata, random_state=args.seed)
    train = pd.read_parquet(PROCESSED, columns=COLUMNS,
                            filters=[("split", "==", "train"), ("row_id", "in", sorted(set(picked.row_id)))])
    train = train.merge(picked[["row_id", "sent_idx"]], on=["row_id", "sent_idx"])
    tr = build(train)
    del train
    print(f"features: train {len(tr['y_sw'])} positions ({time.time() - t0:.0f}s)")
    ysw_tr, ydur_tr = tr["y_sw"], tr["y_dur"]
    m = ysw_tr == 1

    # 1. Fit every requested model on the training sample. Each entry maps an evaluation chunk
    #    (the output of build) to (switch probability, duration probabilities).
    models, configs = {}, {}
    if "majority" in args.models:
        rate = float(ysw_tr.mean())
        dur_major = int(np.bincount(ydur_tr[m], minlength=3).argmax())
        models["majority"] = lambda ev: (np.full(len(ev["y_sw"]), rate), np.eye(3)[np.full(len(ev["y_sw"]), dur_major)])
        configs["majority"] = {"model": "majority", "train_switch_rate": rate, "dur_class": dur_major, "threshold": 0.5}

    if {"logreg", "lexical"} & set(args.models):
        cat_cols = CATEGORICAL + ["strata", "strata_x_lang"]
        Ztr, columns = one_hot(design(tr["X"], tr["strata"]), cat_cols)
        dense = lambda ev: one_hot(design(ev["X"], ev["strata"]), cat_cols, columns)[0]

    if "logreg" in args.models:
        sw_lr = LogReg(seed=args.seed).fit(Ztr, ysw_tr)
        dur_lr = LogReg(seed=args.seed).fit(Ztr[m], ydur_tr[m])

        def predict_logreg(ev):
            z = dense(ev)
            return sw_lr.predict_proba(z)[:, 1], dur_lr.predict_proba(z)

        models["logreg"] = predict_logreg
        configs["logreg"] = {"model": "logreg", "threshold": best_threshold(ysw_tr, sw_lr.predict_proba(Ztr)[:, 1]),
                             "features": FEATURE_NAMES + ["strata", "strata_x_lang"]}

    if "lexical" in args.models:
        counts = Counter(f for feats in tr["lex"] for f in feats)
        vocab = {f: i for i, f in enumerate(sorted(f for f, c in counts.items() if c >= args.min_count))}
        n_lex = {p: sum(f.startswith(p) for f in vocab) for p in ("cur=", "prev=", "bi=")}
        print(f"lexical features kept (count >= {args.min_count}): {n_lex}")
        sparse = lambda ev, z: sp.hstack([sp.csr_matrix(z), lexical_matrix(ev["lex"], vocab)], format="csr")
        Str = sparse(tr, Ztr)
        sw_lex = SparseLogReg(seed=args.seed).fit(Str, ysw_tr)
        dur_lex = SparseLogReg(seed=args.seed).fit(Str[m], ydur_tr[m])

        def predict_lexical(ev):
            s = sparse(ev, dense(ev))
            return sw_lex.predict_proba(s)[:, 1], dur_lex.predict_proba(s)

        models["lexical"] = predict_lexical
        configs["lexical"] = {"model": "lexical logreg", "threshold": best_threshold(ysw_tr, sw_lex.predict_proba(Str)[:, 1]),
                              "min_count": args.min_count, "lexical_features": n_lex,
                              "features": FEATURE_NAMES + ["strata", "strata_x_lang", "cur word", "prev word", "word pair"]}
        del Str
    print(f"fitted {list(models)} ({time.time() - t0:.0f}s)")

    # 2. Predict on the evaluated split one data file at a time (the laptop cannot hold the
    #    features of all 1.8 million validation positions at once), keeping only predictions.
    preds = {k: [] for k in models}
    for part in sorted(PROCESSED.glob("part-*.parquet")):
        df = pd.read_parquet(part, columns=COLUMNS, filters=[("split", "==", args.eval_split)])
        if df.empty:
            continue
        ev = build(df)
        for k, predict in models.items():
            p_sw, p_dur = predict(ev)
            preds[k].append(predictions_frame(ev, p_sw, configs[k]["threshold"], p_dur))
        del df, ev
    print(f"predicted {args.eval_split} ({time.time() - t0:.0f}s)")

    # 3. Score and save each model.
    tag = f"{args.eval_split}_seed{args.seed}"
    for k, parts in preds.items():
        d = pd.concat(parts, ignore_index=True)
        p_dur = d[["p_dur_0", "p_dur_1", "p_dur_2"]].to_numpy()
        res = evaluate(d.strata.to_numpy(), d.y_sw.to_numpy(), d.p_switch.to_numpy(np.float64), d.y_dur.to_numpy(),
                       p_dur.argmax(1), threshold=configs[k]["threshold"])
        common = {"seed": args.seed, "train_per_strata": args.train_per_strata, "eval_split": args.eval_split,
                  "train_positions": int(len(ysw_tr)), "eval_positions": int(len(d))}
        config = {**common, **configs[k]}
        if k == "majority":
            config.pop("threshold")  # the saved week 6 config has none (the 0.5 default)
        save(f"{k}_{tag}", config, res, d, args.add_predictions)
        print(f"{k}:", summary(res))
        if k != "majority":
            print(res[0][["sw_precision", "sw_recall", "sw_f1", "sw_pr_auc", "dur_macro_f1"]].round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
