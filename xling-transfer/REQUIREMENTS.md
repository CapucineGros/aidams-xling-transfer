# Requirements → where they are met

Every item of the brief (`ASSIGNMENT.md`), with the file that answers it. Option chosen: **3, Zero-Shot Cross-Lingual Transfer**, on natural language inference (XNLI, 15 languages).

## Zero-shot transfer goals and challenges (option 3)

| Brief | Where |
|---|---|
| Fine-tune on one language, test on others without target data | `src/training.py` (English-only training, best epoch picked on English dev), `configs/config.yaml` |
| Multilingual encoders | `models/advanced.py::NLIEncoder` with `xlm-roberta-base` and `bert-base-multilingual-cased` |
| Baselines | `models/baseline.py`: majority, overlap LR, hypothesis TF-IDF LR; `scripts/run_baselines.py` |
| Many languages, including low-resource and different scripts | 15 XNLI languages incl. sw, ur, th, hi, ar, zh: `src/preprocessing.py::LANG_INFO` |
| Quantify the transfer gap | `src/evaluation.py::gap_from_english`; report §5.1–5.2; `results/tables.md` T1, T3 |
| Relate the gap to language properties | `src/evaluation.py::typological_distance`, `correlate_gap_with_distance`; T3, `results/figures/gap_vs_distance.png` |
| Alternatives to pure zero-shot | `scripts/translate_test.py` (translate-test, T4); source-language study (T7) |
| Hyperparameter tuning | `scripts/run_experiments.py` groups `tune`, `tune-mbert`; T8; README "Model Architecture" |

## Deliverables

| Brief | Where |
|---|---|
| Repository with the required README sections | `README.md`: Overview, Installation, Dataset, Model Architecture (with tuning), Training, Evaluation, Demo, Docker, Project Structure, Future Work, References |
| Interactive web demo (Streamlit) | `app.py`, run with `streamlit run app.py` |
| Text input or file upload | "Single pair" tab (two text boxes); "Batch" tab (CSV or TXT upload) |
| Real-time prediction | `src/inference.py::Predictor.predict` |
| Visualisation of results | probability bars; word-level occlusion highlighting (`Predictor.explain`); "Results across languages" tab |
| Example inputs | example selector with 11 hand-written pairs in several languages |
| Error handling for invalid inputs | empty or over-long text, malformed uploads and missing checkpoint show messages (the empty-input path and a normal prediction were tested headlessly with Streamlit `AppTest`; the upload paths were not) |
| Performance metrics display | inference time and model size metrics in the demo |
| Technical report (PDF), 5–10 pages | `report.pdf`, source `report/report.md`, built by `scripts/build_pdf.py` (9 pages with references and appendices) |
| Abstract of 150–200 words | report §1 |
| Related work, at least 10 papers | report §3 and References (17 references) |
| Dataset, model, training, implementation | report §4 |
| Baselines | report §5.1, Table 2 |
| At least 3 ablations | report §5.3 training size, §5.4 freezing, §5.5 source language; also §5.6 translate-test, §5.7 learning rate |
| Statistical significance | bootstrap CIs, paired bootstrap, exact McNemar, Welch t-test over 3 seeds, correlation tests: `src/evaluation.py`, tables T2–T6 |
| Error analysis, at least 2 pages, 100+ errors | report §6; `scripts/error_analysis.py` categorizes 24,854 errors; `results/error_analysis.md`, `results/errors.csv` |
| Discussion with ethics and limitations | report §7 |
| Conclusion and future work | report §8; README "Future Work" |
| Code structure | `data/{raw,processed,scripts}`, `models/{baseline,advanced,utils}.py`, `src/{preprocessing,training,evaluation,inference}.py`, `notebooks/{exploration,analysis}.ipynb`, `configs/config.yaml`, `tests/test_model.py`, `app.py`, `Dockerfile`, `requirements.txt`, `README.md`, `report.pdf` |
| Docstrings, comments, type hints | `src/` and `models/` (a few small helpers, e.g. `make_collate`, lack type hints) |
| Unit tests: preprocessing, forward pass, metrics | `tests/test_model.py`, 21 tests (`python -m pytest tests`) |
| Docker | `Dockerfile`, `.dockerignore`; **written but not built or run, Docker was not available on the development machine** |
| 10–15 minute video, sent to the instructor | **Not produced. Must be recorded by the student.** |

## Evaluation criteria

| Criterion | Where |
|---|---|
| Implementation (30) | `src/`, `models/`, `train.py`, `tests/` |
| Experimentation (20) | baselines, 3 seeds, learning-rate grid, 3+ ablations, translate-test, `results/tables.md` |
| Error analysis (15) | report §6, `results/error_analysis.md` |
| Technical report (15) | `report.pdf` |
| Demo and presentation (10) | `app.py`; video still to do |
| Documentation (5) | `README.md`, docstrings, this file |
| Docker and deployment (5) | `Dockerfile` (untested) |

## Prohibited practices

- **Model code:** the classification head, training loop, baselines, metrics, statistics and typology features are implemented in this repository. Only pretrained weights and tokenizers come from the Hugging Face hub (XLM-R, mBERT, OPUS-MT), and they run locally.
- **No commercial API calls:** all inference is local.
- **Attribution:** all papers and the dataset are cited (report references, README).
- **AI assistance:** this repository was developed with a coding assistant. The brief prohibits work done *primarily* by AI assistants, so the student must review, understand and be ready to explain every part, and should check the course rules on disclosure.
