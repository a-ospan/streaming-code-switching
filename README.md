# streaming-code-switching

Predictive multitask learning for streaming code-switching, using the SwitchLingua corpus.
Team 10, CS 6140 Machine Learning, Northeastern University (Fall 2026):
Artykzhan Ospan, Mahamane Bachir Sadou, Mukaila Rafiu.

## Task

At every token *t* of an utterance, using **only tokens 1..t**, predict:

| Target | Type | Definition |
|---|---|---|
| `y_sw` | binary | 1 if token *t+1* is in a different language than token *t* |
| `y_dur` | 3 classes | when `y_sw = 1`: length of the new language segment, binned 1-2, 3-6 or 7+ tokens |

No information from position *t+1* or later may reach the inputs. This is enforced by automated tests, and
checked on the real pretrained models (`results/model_checks/`).

**One model for all language pairs.** Every model (baselines and transformers) is trained once on sentences from
all 15 pairs mixed together. Metrics are computed per stratum and then macro-averaged, so Cantonese-English
(64% of sentences) cannot dominate; sigma is the standard deviation of switch F1 across the 16 strata.

## Data

[`Shelton1013/SwitchLingua_text`](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text) (gated on Hugging Face;
pinned revision `6e048d27`): 234,172 conversations, 974,994 sentences, **15 language pairs** (14 X-English plus
German-French). Hindi-English is reported as two strata (Devanagari and romanized), giving 16 evaluation strata.

## Models

- **XLM-R base with a causal attention mask** (the bidirectional encoder is made to read left to right) and
  **XGLM-564M** (left to right by design), each with two linear heads: switch (2 classes) and duration (3 classes).
- Loss: `lambda_sw * CE(switch) + lambda_dur * CE(duration)`, with `lambda_dur = 0.5` (chosen in week 9).
- 20,000 steps, effective batch 32, AdamW (2e-5 backbone, 1e-3 heads), temperature sampling over pairs
  (alpha 0.3), 3 seeds per backbone. The switch threshold is chosen on training data only.
- Baselines: majority class, logistic regression on prefix features, and a lexical logistic regression that also
  knows the last two words.

## Results (test split, scored once; macro average over 16 strata)

Scored on the 1,513,819 test positions that every model can score; 95% intervals from a bootstrap over
conversations; transformers are the mean of 3 seeds (seed spread at most 0.001). XGLM is scored after the
week 12 alignment fix (runs tagged `_align2`).

| Model | Switch F1 [95% CI] | PR-AUC | sigma of F1 | Duration macro-F1 |
|---|---|---|---|---|
| Majority class | 0.000 | 0.118 | n/a | 0.201 |
| Logistic regression | 0.558 [0.554, 0.562] | 0.533 | 0.079 | 0.534 |
| Lexical logistic regression | 0.592 [0.588, 0.596] | 0.576 | 0.062 | 0.545 |
| XLM-R (causal mask) | 0.713 [0.710, 0.717] | 0.773 | 0.063 | 0.598 |
| **XGLM** | **0.722** [0.718, 0.725] | **0.782** | **0.062** | **0.604** |

- XGLM minus XLM-R: +0.009 [+0.007, +0.010] switch F1, on shared positions and end to end alike; XGLM is
  significantly better in 10 of 16 strata and XLM-R in none.
- Test results are within 0.003 of validation for every model.

### Changes since Update 2 (weeks 12 to 14)

- **Alignment fix.** Update 2 reported that XGLM could not score 3 to 5% of switch points in Cantonese, Chinese
  and Japanese. The cause was our alignment (a lone space piece whose offset XGLM reports differently), not the
  tokenizer. After the fix (`src/streaming.py`, with a test) XGLM loses 0.0% of switch points, and the earlier
  claim that XLM-R wins in those strata is withdrawn.
- **Loss-coefficient ablation.** Lowering `lambda_dur` to 0.25 or 0 keeps raising switch F1 while duration F1
  stays flat: the duration task does not help switch detection (`results/tuning/week12_lambda_dur_grid.csv`).
  The final models were not retrained.
- **Full-data baseline.** The logistic regression refit on all 14.4M training positions (exactly, through
  weighted distinct rows) is no better than on the 838k-position sample.
- **Why pairs differ.** Correlations with switch properties and recall standardized over switch types
  (`results/analysis/week12/`).
- **Error taxonomy and examples** (`results/analysis/week13/`) and an **interactive demo** (`demo/`).
- **Live demo** (notebook step 18): type your own sentence on Colab and the final XGLM model forecasts, at every
  word, whether the next word will switch and for how long (`src/live.py`, tested in `tests/test_live.py`).

Details: `results/comparisons/` (`*_align2` are the corrected comparisons), `results/analysis/`,
`results/tuning/`. Reports: `reports/final_acm/Team10_Final_Report.pdf` (final),
`reports/update2_acm/` (Update 2) and `reports/update1_acm/` (Update 1).

## Repository layout

```
src/                   reusable modules
  data.py              load the corpus (pinned revision) and flatten rows into sentences
  tokens.py            model-independent tokenizer (one token per Chinese character)
  lid.py               token-level language ID: script, word-frequency and context rules
  labels.py            y_sw and y_dur
  splits.py            80/10/10 splits by conversation, stratified, duplicates grouped
  streaming.py         prefix-only alignment of words to a model's subwords (no lookahead)
  dataset.py           PyTorch dataset, batching, temperature sampling over pairs
  features.py          prefix-only baseline features, including the last-two-words features
  metrics.py           per-stratum and macro metrics, sigma of F1, confusion matrix
  model.py             causal dual-head predictor (XLM-R with causal mask, or XGLM)
  live.py              forecasts for typed text, word by word (live demo)
  resources/           romanized Hindi word list (built from the corpus)
scripts/               runnable entry points
  prepare_data.py      tokenize, tag, label and split the whole corpus
  baselines.py         majority, logistic regression and lexical baselines (writes predictions)
  train.py             transformer training (GPU), writes metrics and per-position predictions
  evaluate.py          score a trained run on a split with its saved weights (used once for test)
  compare.py           fair comparison: shared positions or end to end, seeds, bootstrap intervals
  analyze_errors.py    duration per class, switch errors by context, unscorable switch points
  explain_gaps.py      what explains the gaps between pairs: correlations, standardized recall
  baseline_full_data.py logistic regression on all training positions (grouped, weighted)
  error_examples.py    error taxonomy and real examples
  export_demo_data.py  sentences and precomputed predictions for the demo
  check_real_models.py no-lookahead, padding and learning checks on the real pretrained models
  check_alignment.py   tokenizer alignment report
  lid_check.py         hand-validation sheets for the language tags, and their scoring
  build_roman_hindi_lexicon.py, make_report_figures.py, make_paper_figures.py, make_update2_figures.py,
  make_final_figures.py
tests/                 81 pytest tests (labels, splits, no-lookahead, alignment, features, model, metrics,
                       comparison, baselines)
notebooks/
  weeks4-6_pipeline.ipynb   the whole weeks 4-6 pipeline in one self-contained notebook
  train_colab.ipynb         GPU work on Colab: checks, full runs, tuning, final runs, test scoring
results/               small result files: splits, runs (metrics and configs), comparisons, analysis
reports/               Update 1, Update 2 and final reports (ACM LaTeX source and PDF), slides
demo/                  interactive word-by-word demo (open index.html through a local web server)
```

Per-position predictions (`results/runs/*/predictions.parquet`) and model weights (`checkpoints/`) are not
committed: they are large and are regenerated by the scripts.

## How to run

Requires Python 3.10 or later and a Hugging Face account that has accepted the dataset's terms.

```bash
pip install -r requirements.txt
huggingface-cli login                 # once; the dataset is gated
python -m scripts.prepare_data        # about 10 minutes; reuses the committed splits
python -m scripts.baselines --models majority logreg lexical   # about 4 minutes on a laptop
python -m pytest -q tests             # 81 tests, about 2 minutes
```

Transformer training needs a GPU: open `notebooks/train_colab.ipynb` in Colab and follow its steps
(step 14: final runs, step 15: test scoring). On a machine with a GPU, the equivalent command is

```bash
python -m scripts.train --model facebook/xglm-564M --lambda-dur 0.5 --max-steps 20000 \
    --batch-size 32 --fp16 --eval-per-strata 0 --seed 13 --run-name xglm_lamdur0.5_s20000_seed13
python -m scripts.evaluate --run xglm_lamdur0.5_s20000_seed13 --split test
```

Comparisons and analyses (laptop, from the saved predictions):

```bash
python -m scripts.compare --name my_comparison --runs logreg_val_seed13 lexical_val_seed13 \
    xlmr_lamdur0.5_s20000_seed13 xglm_lamdur0.5_s20000_seed13           # add --end-to-end for the other view
python -m scripts.analyze_errors --comparison val_shared_positions_align2 --out-name week12 \
    --xglm-tag _align2 --extended-punct
python -m scripts.explain_gaps
python -m scripts.baseline_full_data
python -m scripts.error_examples
python -m scripts.export_demo_data
python -m scripts.make_final_figures
python -m http.server 8765 --directory demo    # then open http://localhost:8765
```

To rebuild a report, compile its `main.tex` in `reports/final_acm/`, `reports/update2_acm/` or
`reports/update1_acm/` (pdflatex, bibtex, pdflatex twice) or upload that folder to Overleaf.

### Order to reproduce everything

1. `prepare_data` (data, labels, fixed splits), then `pytest`.
2. `baselines` (validation and test predictions).
3. Colab notebook: setup and checks (steps 1 to 8), first full runs (9 and 10), loss tuning (13), final runs
   (14), test scoring (15), XGLM re-scoring after the alignment fix (16), loss-coefficient ablation (17), live demo (18).
4. `compare` (shared positions and `--end-to-end`), then the analysis scripts and `make_final_figures`.

## Conventions

- Splits are fixed (`results/splits/row_splits.csv.gz`, seed 13) and never regenerated.
- Metrics are reported per stratum and as macro averages; switch F1 and PR-AUC rather than accuracy.
- All modeling choices were made on validation; the test split was scored once, at the end, and the models are
  now frozen.
- Results are never overwritten: every run, comparison and evaluation refuses to write into an existing folder.
