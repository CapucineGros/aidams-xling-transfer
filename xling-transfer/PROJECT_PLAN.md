# Project plan and status: zero-shot cross-lingual transfer on XNLI

_Status: all experiments finished. Remaining: the video (yours), a Docker build test, and your review of the code and documents._

Note: the zh source-language run failed to converge at lr 3e-5 (two seeds); it was rerun at lr 2e-5 and the table documents this.

## 1. What the project is

The course brief (`ASSIGNMENT.md.pdf`, B. Dallard) offers 13 NLP final-project options. I chose **option 3, zero-shot cross-lingual transfer**.

- **Task:** natural language inference (entailment / neutral / contradiction) on XNLI.
- **Protocol:** fine-tune on **English only**, then test on 15 languages without any target-language training data: en, fr, es, de, el, bg, ru, tr, ar, vi, th, zh, hi, sw, ur.
- **Models:** XLM-R base and mBERT, each with a custom classification head.
- **Baselines:** majority class, a logistic regression on language-agnostic overlap features, and a TF-IDF logistic regression.

Why this option: medium difficulty, with no heavy data collection. It is not video-free, though. **The 10–15 minute video is mandatory for every option in the brief, and I can't make it for you.**

## 2. Research questions

1. How large is the gap between English and the other languages?
2. Does the gap correlate with typological distance from English or with tokenizer fertility?
3. How do XLM-R and mBERT compare, with significance tests over seeds?
4. What helps or hurts? I plan to study training size, freezing layers, the source language, and translate-test.
5. What kinds of errors are made, and are they shared across languages or specific to transfer?

## 3. Step-by-step plan and status

| # | Step | Status |
|---|------|--------|
| 1 | Read both PDFs, compare the options, pick option 3 | Done |
| 2 | Environment: uv venv, Python 3.11, torch with Apple MPS, transformers | Done |
| 3 | Data download: XNLI dev/test for 15 languages, balanced English MNLI training subsample, machine-translated training sets for de/ru/zh/ar/sw | Done |
| 4 | Preprocessing, dataset and loader code (`src/preprocessing.py`) | Done |
| 5 | Models: baselines (`models/baseline.py`) and XLM-R / mBERT encoder with custom head (`models/advanced.py`) | Done |
| 6 | Training loop, evaluation and statistics (`src/training.py`, `src/evaluation.py`): paired bootstrap, McNemar, CIs, typology correlation | Done |
| 7 | Unit tests (`tests/test_model.py`) | Done, 21 of 21 pass |
| 8 | Baselines run | Done |
| 9 | Learning-rate tuning for XLM-R and mBERT, 3e-5 chosen | Done |
| 10 | Main runs: XLM-R × 3 seeds and mBERT × 3 seeds | Done |
| 11 | Exploration notebook | Done (executed) |
| 12 | Ablations: training size (2k/5k/20k/50k), freezing, source language | Done |
| 13 | Translate-test with Marian opus-mt | Done (de, ru, zh, ar, tr, hi) |
| 14 | `scripts/analyze.py`: tables T1–T8, figures, summary | Done, tables T1–T8 and 4 figures in `results/` |
| 15 | `scripts/error_analysis.py`: more than 100 categorized errors | Done: 24,854 errors categorized in `results/error_analysis.md` |
| 16 | Analysis notebook | Done (executed) |
| 17 | Streamlit demo (`app.py`) | Done: tested headlessly (prediction and empty input) |
| 18 | Dockerfile | Written, **untested** because Docker isn't installed here |
| 19 | `README.md` in the brief's section order | Done |
| 20 | Technical report (5–10 pages, 10+ references, error analysis of 2+ pages) → `report.pdf` | Done |
| 21 | New `REQUIREMENTS.md` mapping every brief item to files → PDF | Done |
| 22 | Optional: CI workflow, slides and speaker script | Done |

## 4. Results so far (real runs, Apple M4 Max)

Test accuracy, 15-language average, trained on 20k English pairs for 2 epochs:

| Model | Result |
|---|---|
| Majority | 33.3% |
| Overlap LR | en 45.7% / avg 42.1% |
| TF-IDF LR | en 59.2% / avg 42.5% |
| mBERT, seeds 42/43/44 | 61.73 / 61.31 / 61.79 |
| XLM-R lr 2e-5, seed 42 | 65.6 (kept as a hyperparameter data point) |
| XLM-R lr 3e-5, seeds 42/43/44 | 66.93 / 67.98 / 66.83 |

- The learning rate was picked on English dev only, so the zero-shot protocol is preserved.
- On the lr 2e-5 run, English scores 75.0%. The lowest languages are Urdu 58.4%, Swahili 60.3%, and Hindi and Thai at about 61%.
- Numbers for the ablations, translate-test and error analysis will be added only after those runs finish.

## 5. Repo map

```
data/scripts/download_xnli.py   data download
src/        preprocessing.py, training.py, evaluation.py, inference.py
models/     baseline.py, advanced.py, utils.py
scripts/    run_baselines.py, run_experiments.py, translate_test.py, analyze.py,
            error_analysis.py, make_notebooks.py, build_pdf.py
configs/config.yaml   train.py   app.py   Dockerfile   requirements.txt
tests/      notebooks/   results/   logs/
```

The original PDFs are backed up in `../originals/`. In `ASSIGNMENT.md.pdf` I only replaced the note block at the top of page 1.

## 6. Things you need to know

- **The video is still required** by the brief and I haven't created it.
- **Docker is untested.** It isn't installed on this machine.
- **The assignment note:** I deliberately did not write "team of two approved by the teacher", because I can't verify it. Add it back if it's true.
- **Reduced scale:** training uses 20k pairs and 2 epochs, so results are lower than published full-scale numbers. The report will say so.
- **Translate-test:** the opus-mt repos only ship legacy pickle weights. I load the safetensors conversion PRs made by the official `SFconvertbot` account, so no pickle is unpickled. el and sw have no opus-mt model, so they are skipped.
- **Caveats for the report:**
  - Typological distance is a coarse measure.
  - The machine-translated training data in the source-language study is a confound.
- **Understanding the code:** the brief allows coding agents but expects you to understand the solution and be able to explain it in the presentation.

## 7. Next steps

1. Wait for the size, freeze, source and translate-test runs to finish.
2. Run `analyze.py` and `error_analysis.py`, and fix any bugs.
3. Build the analysis notebook and test the app.
4. Write the README, report and new REQUIREMENTS, and render the PDFs.
