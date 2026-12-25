"""Build and execute notebooks/exploration.ipynb and notebooks/analysis.ipynb.

Usage: python scripts/make_notebooks.py [exploration|analysis ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]


def md(s: str):
    return nbf.v4.new_markdown_cell(s)


def code(s: str):
    return nbf.v4.new_code_cell(s)


SETUP = "import sys, os; os.chdir(os.path.abspath('..')); sys.path.insert(0, '.')\n" \
        "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n" \
        "from src.preprocessing import *\n"


def exploration() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# Data exploration - XNLI\nEnglish training pairs, parallel dev/test sets in 15 languages. "
           "Run `python data/scripts/download_xnli.py` first."),
        code(SETUP),
        md("## Sizes and label balance"),
        code("rows = []\n"
             "for lang, split in [('en','train'),('en','validation'),('en','test'),('sw','test')]:\n"
             "    ex = load_split(lang, split)\n"
             "    c = pd.Series([LABELS[e.label] for e in ex]).value_counts()\n"
             "    rows.append({'lang': lang, 'split': split, 'n': len(ex), **c.to_dict()})\n"
             "pd.DataFrame(rows)"),
        md("## Length distributions (words, English)"),
        code("ex = load_split('en', 'test')\n"
             "pl = [len(word_tokens(e.premise)) for e in ex]; hl = [len(word_tokens(e.hypothesis)) for e in ex]\n"
             "fig, ax = plt.subplots(1, 2, figsize=(9, 3))\n"
             "ax[0].hist(pl, bins=40); ax[0].set_title('premise length'); ax[1].hist(hl, bins=40); ax[1].set_title('hypothesis length')\n"
             "print(np.percentile(pl, [50, 90, 99]), np.percentile(hl, [50, 90, 99]))"),
        md("## The same test pair in all 15 languages (test sets are parallel)"),
        code("i = 17\n"
             "pd.DataFrame([{'lang': l, 'premise': load_split(l, 'test')[i].premise, 'hypothesis': load_split(l, 'test')[i].hypothesis} for l in ALL_LANGS])"),
        md("## Subword fragmentation per language (XLM-R tokenizer, tokens per character)"),
        code("from transformers import AutoTokenizer\n"
             "tok = AutoTokenizer.from_pretrained('xlm-roberta-base')\n"
             "fert = {l: np.mean([len(tok.tokenize(e.premise)) / len(e.premise) for e in load_split(l, 'test')[:300]]) for l in ALL_LANGS}\n"
             "pd.Series(fert).sort_values().plot.bar(figsize=(7, 3), title='subword tokens per character')"),
        md("## Lexical-overlap heuristic (why overlap baselines beat chance)\nHigh overlap between hypothesis and premise correlates with entailment (McCoy et al., 2019)."),
        code("ex = load_split('en', 'train', n=20000, seed=42)\n"
             "ov = [len(set(word_tokens(e.hypothesis)) & set(word_tokens(e.premise))) / max(len(set(word_tokens(e.hypothesis))), 1) for e in ex]\n"
             "df = pd.DataFrame({'overlap': ov, 'label': [LABELS[e.label] for e in ex]})\n"
             "df.groupby('label').overlap.describe()"),
    ]
    return nb


def analysis() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# Results analysis\nLoads `results/` produced by `scripts/analyze.py` and `scripts/error_analysis.py`."),
        code(SETUP + "import json\nfrom IPython.display import Markdown, Image, display"),
        md("## All tables"),
        code("display(Markdown(open('results/tables.md').read()))"),
        md("## Figures"),
        code("for f in ['per_language', 'gap_vs_distance', 'size_ablation', 'source_matrix']:\n"
             "    p = f'results/figures/{f}.png'\n"
             "    if os.path.exists(p): display(Image(p))"),
        md("## Error analysis"),
        code("err = pd.read_csv('results/errors.csv')\n"
             "print(len(err), 'errors')\n"
             "err.groupby(['category', 'origin']).size().unstack(fill_value=0)"),
        code("err.groupby('lang').origin.value_counts(normalize=True).unstack().round(2)"),
        md("### Random sample of transfer-induced errors (right in English, wrong in the target language)"),
        code("err[err.origin == 'transfer'].sample(8, random_state=0)[['lang', 'gold', 'pred', 'category', 'premise', 'hypothesis', 'en_hypothesis']]"),
    ]
    return nb


def run(name: str, nb: nbf.NotebookNode) -> None:
    out = ROOT / "notebooks" / f"{name}.ipynb"
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    which = sys.argv[1:] or ["exploration", "analysis"]
    if "exploration" in which:
        run("exploration", exploration())
    if "analysis" in which:
        run("analysis", analysis())
