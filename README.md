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

Scored on the 1,503,105 test positions that every model can score; 95% intervals from a bootstrap over
conversations; transformers are the mean of 3 seeds (seed spread at most 0.001).

| Model | Switch F1 [95% CI] | PR-AUC | sigma of F1 | Duration macro-F1 |
|---|---|---|---|---|
| Majority class | 0.000 | 0.118 | n/a | 0.202 |
| Logistic regression | 0.559 [0.555, 0.563] | 0.534 | 0.080 | 0.534 |
| Lexical logistic regression | 0.593 [0.589, 0.597] | 0.577 | 0.064 | 0.545 |
| XLM-R (causal mask) | 0.713 [0.710, 0.717] | 0.773 | 0.064 | 0.598 |
| **XGLM** | **0.722** [0.719, 0.726] | **0.783** | **0.063** | **0.604** |

- XGLM minus XLM-R: +0.009 [+0.008, +0.010] switch F1, significant in 11 of 16 strata, never the reverse.
- End to end (positions a tokenizer cannot score count as misses), the gap shrinks to +0.005, and XLM-R is
  better in Cantonese, Chinese and Japanese, where XGLM cannot score 3 to 5% of the switch points.
- Test results are within 0.003 of validation for every model.

Details: `results/comparisons/` (test and validation comparisons), `results/analysis/week11/` (error
breakdowns), `results/tuning/week9_summary.csv` (loss tuning). Reports: `reports/update2_acm/Team10_ProjectUpdate2_Report.pdf`
(Update 2) and `reports/update1_acm/` (Update 1).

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
  resources/           romanized Hindi word list (built from the corpus)
scripts/               runnable entry points
  prepare_data.py      tokenize, tag, label and split the whole corpus
  baselines.py         majority, logistic regression and lexical baselines (writes predictions)
  train.py             transformer training (GPU), writes metrics and per-position predictions
  evaluate.py          score a trained run on a split with its saved weights (used once for test)
  compare.py           fair comparison: shared positions or end to end, seeds, bootstrap intervals
  analyze_errors.py    duration per class, switch errors by context, unscorable switch points
  check_real_models.py no-lookahead, padding and learning checks on the real pretrained models
  check_alignment.py   tokenizer alignment report
  lid_check.py         hand-validation sheets for the language tags, and their scoring
  build_roman_hindi_lexicon.py, make_report_figures.py, make_paper_figures.py, make_update2_figures.py
tests/                 68 pytest tests (labels, splits, no-lookahead, features, model, metrics, comparison)
notebooks/
  weeks4-6_pipeline.ipynb   the whole weeks 4-6 pipeline in one self-contained notebook
  train_colab.ipynb         GPU work on Colab: checks, full runs, tuning, final runs, test scoring
results/               small result files: splits, runs (metrics and configs), comparisons, analysis
reports/               Update 1 and Update 2 reports (ACM LaTeX source and PDF), slides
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
python -m pytest -q tests             # 68 tests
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
python -m scripts.analyze_errors
python -m scripts.make_update2_figures
```

To rebuild a report, compile its `main.tex` in `reports/update2_acm/` or `reports/update1_acm/` (pdflatex,
bibtex, pdflatex twice) or upload that folder to Overleaf.

## Conventions

- Splits are fixed (`results/splits/row_splits.csv.gz`, seed 13) and never regenerated.
- Metrics are reported per stratum and as macro averages; switch F1 and PR-AUC rather than accuracy.
- All modeling choices were made on validation; the test split was scored once, at the end, and the models are
  now frozen.
- Results are never overwritten: every run, comparison and evaluation refuses to write into an existing folder.
