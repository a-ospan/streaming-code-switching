"""Week 13: error taxonomy and real examples (validation split).

XGLM's decision at a position is the majority vote of its 3 seeds (runs re-scored after the week 12
alignment fix); its switch probability is the mean over seeds. Each validation position is joined
with its context (punctuation after word t, Arabic and Devanagari marks included), the true
duration of the new segment, and the text, and classified as:

- missed switch (false negative): after punctuation / no punctuation + insertion (1-2 tokens) /
  no punctuation + longer segment;
- false alarm (false positive): after punctuation / no punctuation;
- duration error: a detected switch whose duration class is wrong (3-6 called 1-2, and so on).

name_like marks switch points whose next word is a capitalized Latin word, not "I", that does not
start a new sentence (no sentence-final mark before it): a rough proxy for names, brands and titles.
Our labels count such words as switches (a known limitation), so recall on them shows whether that
labeling makes switches harder to predict. It is a proxy: capitalized ordinary words also match.

Outputs (results/analysis/week13/):
- error_taxonomy.csv: per stratum, the share of each error type among XGLM's errors, and recall on
  name-like vs other switch points;
- error_examples.csv and error_examples.md: a few real examples per type from contrasting pairs,
  plus successes (mid-clause switches XGLM catches and the lexical baseline misses). Each shows
  the prefix the model saw, then " ‖ " and the next words it had not seen.

Run: python -m scripts.error_examples [--per-type 2] [--seed 0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_errors import contexts, groups
from scripts.compare import load

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "sentences"
OUT = ROOT / "results" / "analysis" / "week13"
DUR = ["1-2", "3-6", "7+"]
SHOW = ["Cantonese-English", "Philippines-English", "Hindi-English (romanized)", "Spanish-English",
        "Korean-English", "Arabic-English"]


def positions() -> pd.DataFrame:
    """Every validation target position with labels, both models' predictions and its context."""
    lex = load("lexical_val_seed13")[["key", "strata", "y_sw", "y_dur", "p_switch", "sw_pred"]]
    lex = lex.rename(columns={"p_switch": "p_lex", "sw_pred": "pred_lex"})
    p, votes, dur = 0.0, 0, None
    runs = groups("_align2")["xglm"]
    for run in runs:
        d = load(run).set_index("key")
        p = p + lex.key.map(d.p_switch).astype(float)
        votes = votes + lex.key.map(d.sw_pred).fillna(0).astype(int)
        dur = lex.key.map(d.dur_pred) if dur is None else dur
    lex["p_xglm"] = p / len(runs)
    lex["pred_xglm"] = (votes >= 2).astype(int)        # majority of the 3 seeds; unscorable counts as no switch
    lex["dur_xglm"] = dur
    ctx = contexts(extended=True).set_index("key")[["punct"]]
    return lex.join(ctx, on="key")


def sentences() -> pd.DataFrame:
    cols = ["row_id", "sent_idx", "text", "starts", "ends", "tokens"]
    s = pd.read_parquet(PROCESSED, columns=cols, filters=[("split", "==", "val")])
    return s.set_index(["row_id", "sent_idx"])


def classify(d: pd.DataFrame) -> pd.Series:
    after = d.punct.isin(["comma", "final"])
    kind = pd.Series("", index=d.index)
    fn = (d.y_sw == 1) & (d.pred_xglm == 0)
    fp = (d.y_sw == 0) & (d.pred_xglm == 1)
    kind[fn & after] = "missed: after punctuation"
    kind[fn & ~after & (d.y_dur == 0)] = "missed: no punctuation, insertion 1-2"
    kind[fn & ~after & (d.y_dur > 0)] = "missed: no punctuation, longer"
    kind[fp & after] = "false alarm: after punctuation"
    kind[fp & ~after] = "false alarm: no punctuation"
    dur_err = (d.y_sw == 1) & (d.pred_xglm == 1) & (d.y_dur >= 0) & (d.dur_xglm != d.y_dur)
    kind[dur_err] = "duration: " + d.y_dur[dur_err].map(lambda c: DUR[int(c)]) + " called " + \
        d.dur_xglm[dur_err].map(lambda c: DUR[int(c)])
    caught = (d.y_sw == 1) & (d.pred_xglm == 1) & ~after & (d.pred_lex == 0)
    kind[caught & (kind == "")] = "success: mid-clause switch, lexical baseline missed it"
    return kind


def render(s: pd.DataFrame, key: int) -> tuple[str, str, str]:
    row_id, sent_idx, t = key // 1_000_000, (key // 1000) % 1000, key % 1000
    r = s.loc[(row_id, sent_idx)]
    nxt = int(r.starts[t + 1])
    last = min(t + 3, len(r.starts) - 1)
    return r.text[:nxt].rstrip(), r.text[nxt:int(r.ends[last])], r.tokens[t + 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=2, help="examples per error type and shown pair")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    d = positions()
    s = sentences()
    d["kind"] = classify(d)

    # name-like switch points: the next word is a capitalized Latin word that is not "I" and does not
    # start a new sentence (no sentence-final mark before it), a rough proxy for names, brands, titles
    swm = d.y_sw == 1
    nxt = [render(s, int(k))[2] for k in d.key[swm].to_numpy()]
    cap = np.array([w[:1].isupper() and w[:1].isascii() and w.isalpha() and w != "I" for w in nxt])
    name_like = pd.Series(cap & (d.punct[swm] != "final").to_numpy(), index=d.index[swm])
    d["name_like"] = False
    d.loc[name_like.index, "name_like"] = name_like.to_numpy()

    # 1. taxonomy: share of each error type among XGLM's errors, per stratum and macro over strata
    err = d[d.kind.str.startswith(("missed", "false alarm"))]
    tax = pd.crosstab(err.strata, err.kind, normalize="index")
    sw = d[d.y_sw == 1]
    rec = sw.groupby(["strata", "name_like"], observed=True).pred_xglm.mean().unstack()
    rec.columns = ["recall_other_switches", "recall_name_like"]
    tax = tax.join(rec).join(sw.groupby("strata", observed=True).name_like.mean().rename("name_like_share"))
    tax.loc["macro"] = tax.mean()
    tax.round(4).to_csv(OUT / "error_taxonomy.csv")

    # 2. examples
    rng = np.random.default_rng(args.seed)
    rows = []
    for kind in sorted(k for k in d.kind.unique() if k):
        for st in SHOW:
            cand = d[(d.kind == kind) & (d.strata == st)]
            if cand.empty:
                continue
            for i in rng.choice(len(cand), size=min(args.per_type, len(cand)), replace=False):
                r = cand.iloc[i]
                prefix, future, _ = render(s, int(r.key))
                rows.append({"type": kind, "strata": st, "prefix_seen": prefix, "next_unseen": future,
                             "true_switch": int(r.y_sw), "true_duration": DUR[int(r.y_dur)] if r.y_dur >= 0 else "",
                             "p_switch_xglm": round(float(r.p_xglm), 3), "p_switch_lexical": round(float(r.p_lex), 3),
                             "name_like": bool(r.name_like)})
    ex = pd.DataFrame(rows)
    ex.to_csv(OUT / "error_examples.csv", index=False, encoding="utf-8")
    with open(OUT / "error_examples.md", "w", encoding="utf-8") as fh:
        fh.write("# Error examples (validation, XGLM majority of 3 seeds)\n\n")
        fh.write("Each line: the prefix the model saw ‖ the next words it had not seen. p = switch probability.\n")
        for kind, g in ex.groupby("type", sort=False):
            fh.write(f"\n## {kind}\n\n")
            for r in g.itertuples():
                dur = f", true duration {r.true_duration}" if r.true_duration else ""
                fh.write(f"- **{r.strata}**: {r.prefix_seen} ‖ {r.next_unseen}  \n"
                         f"  true switch {r.true_switch}{dur}; p XGLM {r.p_switch_xglm}, p lexical {r.p_switch_lexical}"
                         f"{'; name-like' if r.name_like else ''}\n")

    pd.set_option("display.width", 220)
    print(tax.loc["macro"].round(3).to_string())
    print(f"\nexamples: {len(ex)} -> {OUT}")


if __name__ == "__main__":
    main()
