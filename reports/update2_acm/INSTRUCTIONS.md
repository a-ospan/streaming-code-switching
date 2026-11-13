# Project Update 2 (week 10): instructions, rubric and checklist

**Due: Monday, November 16, 2026, 11:59 pm. 30 points. File upload, one submission per team.**

## What to submit

1. Slide deck (PDF)
2. Python code (GitHub link added in the report)
3. Project report (ACM format, PDF, at most 10 pages, template from Overleaf:
   https://www.acm.org/publications/proceedings-template)

For the report: continue working on the proposal draft and add a detailed experimentation and results analysis
section. It should include:

- **Problem Description**: brief description of the problem area and why.
- **Background**: review at least 15 conference papers (no online news or articles). Describe each paper with
  three guidelines: what the paper is about; 1 to 2 lines on what they did to solve the problem; a 1-line
  conclusion.
- **Dataset**: describe the dataset in detail and any pre-processing work.
- **Methodology**: describe the initial experimentation.
- **Result Analysis**: describe and analyze the results, with visual representations (graphs, tables).
- **Final stage plan**: briefly describe the plan for the coming weeks.

## Rubric (30 points)

| Criterion | Points | What is graded |
|---|---|---|
| Progress from Project Update 1 | 5 | clearly addresses the feedback from Update 1; meaningful advances in problem formulation, data analysis and modeling |
| Quality of work | 7 | strong justification of methodology and experimental approach; rigorous analysis of data and results; meaningful interpretation with appropriate evaluation metrics |
| Presentation delivery | 5 | clear, confident and engaging; effective communication of key findings and technical details; within the 15-minute limit |
| Slide and PDF report quality | 5 | slides concise, well structured and visually appealing; report detailed, clear and logically ordered; proper citations and references |
| Coding and implementation | 8 | code well documented and structured; proper use of algorithms, models and preprocessing; efficient, reproducible, good programming practices |

Rating levels: Exceptional (full points), Good (completes all requirements), Average (needs improvement), Poor.

## Checklist

| Requirement | Where | Status |
|---|---|---|
| Report in ACM format, at most 10 pages | `Team10_ProjectUpdate2_Report.pdf` (acmart `sigconf`, 6 pages) | done |
| Problem Description | report section 1 | done |
| Feedback from Update 1 addressed (one model per stratum or one for all?) | report section 1 "Response to Update 1 feedback", section 4.1; slide 4 | done: one model for all strata, metrics per stratum then macro-averaged |
| At least 15 conference papers, each with what / how / 1-line conclusion | report section 2: 16 conference papers plus 2 workshop papers and 1 poster, all verified | done |
| Dataset and pre-processing | report section 3 | done |
| Methodology | report section 4 (model, causal mask and checks, alignment, training, baselines, evaluation protocol) | done |
| Result Analysis with graphs and tables | report section 5: 3 figures, 6 tables, test results with 95% intervals | done |
| Final stage plan | report section 6 | done |
| GitHub link in the report | abstract: https://github.com/a-ospan/streaming-code-switching | link in place; **push weeks 7-11 to the team repo after the team meeting** |
| Slide deck as PDF | Slides artifact, 13 slides with speaker notes | **export to PDF** (Share > Export > PDF) |
| Presentation within 15 minutes | speaker notes are about 1 minute per slide | **rehearse once and time it** |
| Code documented and reproducible | `README.md` (how to run every step), 68 tests, `notebooks/train_colab.ipynb` | done |

## Sources of every number

All numbers in the report and slides come from committed result files: `results/comparisons/test_shared_positions`,
`results/comparisons/test_end_to_end`, `results/analysis/week11`, `results/tuning/week9_summary.csv` and
`results/runs/*/overall.json`. Figures are regenerated with `python -m scripts.make_update2_figures`.
