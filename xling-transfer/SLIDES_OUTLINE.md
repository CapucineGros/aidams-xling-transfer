# Slide outline (11 slides, matches `VIDEO_SCRIPT.md`)

Keep slides light: one message per slide, large figures, little text. Figures are in `results/figures/`; tables are in `results/tables.md`. Slides 1–3 and 11 are slides; slides 4–10 can be screen shares of the report, the code and the app.

| # | Time | Title | Content | Visual |
|---|---|---|---|---|
| 1 | 0:00 | Zero-shot cross-lingual transfer on XNLI | Your name, course, option 3. One-line question: *Train on English only. How well does it work in 14 other languages?* | Title only |
| 2 | 0:45 | The task | Natural language inference: entailment / neutral / contradiction. One example per label (use the English guitar example: "A man is playing guitar" → "A person is making music" / "Nobody is making music" / "The man is in a band"). | Three-row example table |
| 3 | 1:15 | The protocol | Train: 20k English pairs (MNLI). Select on English dev only. Test: XNLI test, 15 languages, 5,010 parallel pairs each. Reduced scale: 20k pairs, 2 epochs, one laptop. | Simple arrow diagram: English train → model → 15 test languages |
| 4 | 2:00 | Models | XLM-R base (278M), mBERT (178M), custom head: Dropout → Linear → Tanh → Dropout → Linear(3). Baselines: majority, overlap LR, hypothesis TF-IDF LR. LR chosen by grid on English dev: 3e-5. | Screen share of `models/advanced.py` |
| 5 | 3:30 | Main results | XLM-R 67.2%, mBERT 61.6%, TF-IDF 42.5%, majority 33.3% (15-language average, 3 seeds). Welch p = 0.001. | `per_language.png` |
| 6 | 4:45 | What explains the gap? | Gap to English: 4 points (es) to 16 (sw). Typological distance and fertility: not significant (n = 14). Conclusion: inconclusive. | `gap_vs_distance.png` |
| 7 | 5:30 | Ablations | Size: 5k → 52%, 50k → 70%. Freezing embeddings: +1.1. Source language: ru, ar, zh ≈ en; sw weak; zh failed at lr 3e-5. Translate-test: +2 for de, zh, ar, tr; hi −5. | `size_ablation.png` and `source_matrix.png` side by side, or one small table |
| 8 | 8:00 | Where does it fail? | 24,854 errors. 46% transfer-induced (es 38% → sw 58%); shared errors constant (≈850). Categories: negation, quantifiers, numbers; 39% uncategorized. Most common error: entailment → neutral. | Table "shared vs transfer" (T in `error_analysis.md`) |
| 9 | 9:15 | Two examples | The negation example (French) and the numbers example (Hindi), with the English original. | Two quoted text boxes |
| 10 | 10:00 | Live demo | Screen share of the Streamlit app (script lists the steps). | Live app |
| 11 | 12:00 | Limitations and conclusion | Limits: reduced scale, one seed in ablations, coarse typology, machine-translated training data, rule-based categories. Conclusion in one sentence. Future work in one line. Repo, report and Docker. | Text only |

## Tips

- Export the slides as images or use the report pages directly, so you don't have to design anything new.
- Put every number on a slide only if you can say where it comes from (table name in `results/tables.md`).
- Keep the Chinese-failure and Docker caveats visible on slides 7 and 11; leaving them out would make the results look cleaner than they are.
- Record the demo (slide 10) last, after a full dry run, and make sure `models/checkpoints/xlmr-main.pt` exists.
