# Zero-shot cross-lingual transfer on XNLI (option 3)

## Overview

Large multilingual encoders can be fine-tuned on labelled data in one language and then applied to others without any target-language training data. This is zero-shot cross-lingual transfer. This project studies it on natural language inference (NLI): given a premise and a hypothesis, predict *entailment*, *neutral* or *contradiction*.

**Protocol.** Models are fine-tuned on English only (a class-balanced 20k-pair subsample of MNLI, the English XNLI training set) and tested on the XNLI test sets of 15 languages. Hyperparameters and the best epoch are selected on **English dev data only**, so no target-language labels are used for model selection.

**Approach.** We compare XLM-R base and mBERT (each with our own classification head) against three non-neural baselines, with 3 seeds per model and significance tests. We then run ablations: training size, freezing, source language, and translate-test with Marian MT. Finally we analyse the correlation of the transfer gap with language properties, and categorize all 24,854 errors of the main model. Everything is run at reduced scale (20k pairs, 2 epochs) on one Apple M4 Max laptop, so absolute accuracies are below published full-scale numbers.

**Headline results** (test accuracy, 15-language average, 3 seeds): XLM-R 67.2 ± 0.6, mBERT 61.6 ± 0.3, best non-neural baseline 42.5, majority 33.3. The report is in `report.pdf` and all tables are in `results/tables.md`.

## Installation

Prerequisites: Python 3.11 (3.9+ should work), about 10 GB of disk, optional GPU. On Apple silicon the code uses MPS automatically; otherwise CUDA or CPU.

```bash
git clone <your-repo> xling-transfer
cd xling-transfer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

- **XNLI** (Conneau et al., 2018), from the Hugging Face hub `facebook/xnli`: human-translated dev (2,490 pairs) and test (5,010 pairs) in 15 languages (en, fr, es, de, el, bg, ru, tr, ar, vi, th, zh, hi, sw, ur). Dev and test are parallel across languages. Both are balanced (test: 1,670 pairs per class).
- **English training data:** the XNLI English training set (MNLI). `data/scripts/download_xnli.py` stores a class-balanced 99,999-pair subsample (33,333 per class); experiments use 20k pairs by default.
- **Machine-translated training sets** (de, ru, zh, ar, sw) from the XNLI release, used only for the source-language study.
- **Preprocessing** (`src/preprocessing.py`): Unicode NFKC normalisation, control-character removal, whitespace cleaning, pair validation (non-empty), class-stratified subsampling, dynamic padding with length-sorted evaluation batches, max length 128 subword tokens.

```bash
python data/scripts/download_xnli.py            # about 55 MB plus translated train sets
```

## Model Architecture

`models/advanced.py::NLIEncoder` wraps a pretrained encoder (`xlm-roberta-base`, 278M parameters, or `bert-base-multilingual-cased`, 178M) with a custom head on the first-token hidden state: Dropout(0.1) → Linear(h, h) → Tanh → Dropout(0.1) → Linear(h, 3). The encoder's own pooler is not used. Premise and hypothesis are encoded as one sequence pair.

**Baselines** (`models/baseline.py`): majority class; logistic regression on language-agnostic overlap and length features; logistic regression on hypothesis TF-IDF plus overlap features.

**Hyperparameter tuning** (T8 in `results/tables.md`). Grid over learning rate on 10k English pairs, English dev accuracy:

| lr | XLM-R | mBERT |
|---|---|---|
| 1e-5 | 61.97 | - |
| 2e-5 | 67.75 | 69.44 |
| 3e-5 | 69.28 | 69.52 |
| 5e-5 | 67.07 | 69.04 |

3e-5 was chosen for both. Fixed: AdamW, weight decay 0.01 (not on bias and LayerNorm), 10% warmup then linear decay, gradient clipping 1.0, batch 32, 2 epochs, dropout 0.1. Note: the Chinese-source run in the source-language study is unstable at 3e-5 and uses 2e-5 (see report).

## Training

```bash
python train.py --config configs/config.yaml                      # XLM-R main run
python train.py --config configs/config.yaml --set name=mbert model_name=bert-base-multilingual-cased
python scripts/run_baselines.py                                   # baselines
python scripts/run_experiments.py main size freeze source         # all experiment groups
python scripts/translate_test.py                                  # translate-test (needs models/checkpoints/xlmr-main.pt)
```

Each run writes `config.json`, `metrics.json` and `preds.npz` to `results/runs/<name>/`. One 20k-pair, 2-epoch XLM-R run takes about 6 minutes on an M4 Max.

Note on Marian weights: the `Helsinki-NLP/opus-mt-<lang>-en` repositories only ship legacy `pytorch_model.bin` weights on their main branch, which are not safe to load from an untrusted source. `scripts/translate_test.py` instead loads the `safetensors` conversions from the open pull requests made by the `SFconvertbot` account (`SAFETENSORS_PR`).

## Evaluation

```bash
python scripts/analyze.py          # tables T1-T8, figures, summary.json
python scripts/error_analysis.py   # results/error_analysis.md, results/errors.csv
```

- **Accuracy** per language is the main metric (XNLI is balanced, so accuracy equals recall on average), plus **macro-F1** and confusion matrices.
- **Statistics:** bootstrap 95% CIs, paired bootstrap and exact McNemar for model comparisons on the same test items, Welch t-test over seeds, Pearson and Spearman correlation of the English gap with typological distance and tokenizer fertility.
- **Results:** XLM-R beats mBERT by 5.6 points on average (Welch p = 0.0014), with the largest gap on Thai (+19.7) and Swahili (+10.3). The transfer gap is 4 to 16 points and is largest for Swahili and Urdu. Neither coarse typological distance nor fertility correlates significantly with the gap (n = 14). Translate-test helps for de, zh, ar and tr (+1.6 to +2.5), not for ru, and hurts for hi (-4.9). Freezing embeddings costs nothing (+1.1). Full tables and discussion: `results/tables.md`, `report.pdf`.
- **Error analysis:** 24,854 errors categorized by rule-based categories, split into errors shared with English and transfer-induced errors (46%).

## Demo

```bash
streamlit run app.py
```

Tabs: single pair (example selector across languages, probability bars, occlusion-based highlighting of influential words, latency and model size), batch upload (CSV or TXT, `premise ||| hypothesis`, max 200 rows), and results across languages. Invalid input (empty text, bad files) shows an error message. It needs `models/checkpoints/xlmr-main.pt`, which `train.py` writes.

Cf. `demo.mp4`

## Docker

```bash
docker build -t xling-transfer .
docker run -p 8501:8501 xling-transfer
```

The image uses CPU torch and exposes port 8501. **Caveat: this Dockerfile was written but could not be built on the development machine (Docker not installed).** The checkpoint must be present in `models/checkpoints/` when building.

## Project Structure

```
xling-transfer/
├── data/{raw,processed,scripts}   downloaded data, cached translations, download script
├── models/{baseline,advanced,utils}.py
├── src/{preprocessing,training,evaluation,inference}.py
├── scripts/                       experiment runners, analysis, error analysis, notebooks, PDF build
├── configs/config.yaml
├── notebooks/{exploration,analysis}.ipynb
├── tests/test_model.py            21 unit tests (python -m pytest tests)
├── results/                       runs, tables.md, figures, error analysis
├── app.py  train.py  Dockerfile  requirements.txt
└── README.md  report.pdf  REQUIREMENTS.md
```

## Future Work

Full-scale training (all 393k MNLI pairs, more epochs) and XLM-R large; tuning the learning rate per source language (Chinese and Swahili runs were unstable or weak); more seeds in the ablations; richer typological features (WALS, lang2vec) instead of our four coarse features; translate-train; adapter-based methods; a human-annotated error taxonomy instead of rule-based categories.

## References

Conneau et al. 2018 (XNLI); Williams et al. 2018 (MNLI); Devlin et al. 2019 (BERT); Conneau et al. 2020 (XLM-R); Pires et al. 2019; Wu and Dredze 2019; Hu et al. 2020 (XTREME); Lauscher et al. 2020; Artetxe et al. 2020; K et al. 2020; Poliak et al. 2018; McCoy et al. 2019; Berg-Kirkpatrick et al. 2012; Tiedemann and Thottingal 2020 (OPUS-MT); Loshchilov and Hutter 2019 (AdamW); Wolf et al. 2020 (Transformers). Full list in `report.pdf`.
