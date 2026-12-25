"""Streamlit demo: zero-shot cross-lingual NLI.  Run: streamlit run app.py"""
from __future__ import annotations

import html
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.inference import CHECKPOINT_DIR, Predictor
from src.preprocessing import LABELS, LANG_INFO

ROOT = Path(__file__).resolve().parent
COLORS = {"entailment": "#2e9e5b", "neutral": "#c9a227", "contradiction": "#d2483f"}

# Hand-written illustrative pairs (expected label in the last field; not taken from XNLI).
EXAMPLES = {
    "English - entailment": ("A man is playing a guitar on stage.", "A man is making music.", "en"),
    "English - contradiction": ("The children are playing football in the street.", "The children are asleep at home.", "en"),
    "English - neutral": ("A woman is reading a book in the park.", "The woman is waiting for her friend.", "en"),
    "French - entailment": ("Un homme joue de la guitare sur scène.", "Un homme fait de la musique.", "fr"),
    "German - contradiction": ("Eine Frau liest ein Buch im Park.", "Die Frau schläft im Bett.", "de"),
    "Spanish - contradiction": ("Los niños juegan al fútbol en la calle.", "Los niños están dormidos en casa.", "es"),
    "Russian - contradiction": ("Женщина читает книгу в парке.", "Женщина спит в кровати.", "ru"),
    "Chinese - entailment": ("一个男人在舞台上弹吉他。", "这个男人在做音乐。", "zh"),
    "Arabic - entailment": ("الرجل يعزف على الغيتار على المسرح.", "الرجل يصنع الموسيقى.", "ar"),
    "Hindi - entailment": ("एक आदमी मंच पर गिटार बजा रहा है।", "आदमी संगीत बना रहा है।", "hi"),
    "Swahili - contradiction": ("Mwanamke anasoma kitabu bustanini.", "Mwanamke amelala kitandani.", "sw"),
}


@st.cache_resource(show_spinner="Loading model...")
def load_predictor(path: str) -> Predictor:
    return Predictor(path)


def render_highlight(units: list[tuple[str, float]], joiner: str = " ") -> str:
    """HTML where each unit is shaded by its occlusion importance (green = supports, red = opposes)."""
    scale = max((abs(v) for _, v in units), default=0) or 1.0
    parts = []
    for u, v in units:
        a = min(abs(v) / scale, 1.0) * 0.75
        col = f"rgba(46,158,91,{a:.2f})" if v >= 0 else f"rgba(210,72,63,{a:.2f})"
        parts.append(f'<span title="{v:+.3f}" style="background:{col};padding:2px 3px;border-radius:3px">{html.escape(u)}</span>')
    return joiner.join(parts)


def prob_bars(probs: dict[str, float]) -> None:
    for lab in LABELS:
        st.markdown(f"**{lab}** &nbsp; {probs[lab]*100:.1f}%")
        st.progress(min(max(probs[lab], 0.0), 1.0))


st.set_page_config(page_title="Zero-shot cross-lingual NLI", page_icon="🌍", layout="wide")
st.title("🌍 Zero-shot cross-lingual NLI")
st.caption("XLM-R fine-tuned on **English** XNLI only. Give it a premise and a hypothesis in any of 100 languages; "
           "it says whether the premise entails, contradicts or is neutral to the hypothesis.")

ckpts = sorted(CHECKPOINT_DIR.glob("*.pt")) if CHECKPOINT_DIR.exists() else []
if not ckpts:
    st.error("No checkpoint found in models/checkpoints/. Train one first: `python train.py --config configs/config.yaml`.")
    st.stop()
ckpt = st.sidebar.selectbox("Model checkpoint", ckpts, format_func=lambda p: p.stem)
pred = load_predictor(str(ckpt))
st.sidebar.markdown(f"**Encoder:** `{pred.model_name}`  \n**Device:** `{pred.device}`  \n**Size:** {pred.size_mb:.0f} MB (fp32)")

tab1, tab2, tab3 = st.tabs(["Single pair", "Batch (CSV / TXT upload)", "Results across languages"])

with tab1:
    choice = st.selectbox("Example inputs", ["(write your own)"] + list(EXAMPLES))
    default_p, default_h, _ = EXAMPLES.get(choice, ("", "", ""))
    c1, c2 = st.columns(2)
    premise = c1.text_area("Premise", default_p, key=f"p-{choice}", height=110)
    hypothesis = c2.text_area("Hypothesis", default_h, key=f"h-{choice}", height=110)
    if st.button("Predict", type="primary"):
        try:
            r = pred.predict(premise, hypothesis)
            expl = pred.explain(premise, hypothesis)
        except ValueError as e:                      # empty / too long input
            st.error(str(e))
        except Exception as e:                       # noqa: BLE001 - never crash the demo
            st.error(f"Unexpected error: {e}")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Prediction", r["label"]); m2.metric("Confidence", f"{100*r['confidence']:.1f}%")
            m3.metric("Inference time", f"{r['latency_ms']:.0f} ms"); m4.metric("Model size", f"{pred.size_mb:.0f} MB")
            st.markdown(f'<div style="border-left:6px solid {COLORS[r["label"]]};padding-left:10px;font-size:1.1rem">'
                        f'Predicted: <b>{r["label"]}</b></div>', unsafe_allow_html=True)
            left, right = st.columns(2)
            with left:
                st.subheader("Class probabilities"); prob_bars(r["probs"])
            with right:
                st.subheader("Which hypothesis words matter?")
                joiner = " " if " " in hypothesis.strip() else ""
                st.markdown(render_highlight(expl, joiner), unsafe_allow_html=True)
                st.caption("Occlusion: shade = drop in the predicted-class probability when the unit is removed "
                           "(green supports, red opposes). Unspaced scripts are cut into 2-character chunks.")

with tab2:
    st.write("Upload a **.csv** with `premise` and `hypothesis` columns, or a **.txt** with one `premise ||| hypothesis` per line (max 200 rows).")
    up = st.file_uploader("File", type=["csv", "txt"])
    if up is not None:
        try:
            raw = up.read().decode("utf-8")
            if up.name.endswith(".csv"):
                df = pd.read_csv(io.StringIO(raw))
                if not {"premise", "hypothesis"} <= set(df.columns):
                    raise ValueError("CSV must contain the columns `premise` and `hypothesis`.")
            else:
                pairs = [l.split("|||") for l in raw.splitlines() if l.strip()]
                if any(len(p) != 2 for p in pairs):
                    raise ValueError("Every non-empty line of the TXT must be `premise ||| hypothesis`.")
                df = pd.DataFrame(pairs, columns=["premise", "hypothesis"])
            if len(df) == 0:
                raise ValueError("The file contains no rows.")
            if len(df) > 200:
                st.warning("Only the first 200 rows are processed.")
                df = df.head(200)
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as e:
            st.error(f"Could not read the file: {e}")
        else:
            out, bar = [], st.progress(0.0)
            for i, row in enumerate(df.itertuples(index=False)):
                try:
                    r = pred.predict(str(row.premise), str(row.hypothesis))
                    out.append({"prediction": r["label"], "confidence": round(r["confidence"], 3), "ms": round(r["latency_ms"])})
                except ValueError as e:
                    out.append({"prediction": f"ERROR: {e}", "confidence": None, "ms": None})
                bar.progress((i + 1) / len(df))
            res = pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)
            st.dataframe(res, width="stretch")
            st.bar_chart(res["prediction"].value_counts())
            st.download_button("Download predictions (CSV)", res.to_csv(index=False), "predictions.csv")

with tab3:
    m_path = ROOT / "results" / "runs" / ckpt.stem / "metrics.json"
    if m_path.exists():
        m = json.loads(m_path.read_text())
        df = pd.DataFrame([{"lang": l, "language": LANG_INFO[l]["name"], "accuracy (%)": 100 * v["acc"]}
                           for l, v in m["per_language"].items()])
        st.subheader(f"Test accuracy of {ckpt.stem} (XNLI test, 5010 pairs per language, trained on English only)")
        st.bar_chart(df.set_index("lang")["accuracy (%)"])
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info("No stored evaluation for this checkpoint (results/runs/<name>/metrics.json).")
    fig = ROOT / "results" / "figures" / "per_language.png"
    if fig.exists():
        st.image(str(fig), caption="Baselines, mBERT and XLM-R, all languages")
