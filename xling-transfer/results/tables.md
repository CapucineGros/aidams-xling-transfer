## T1 - Test accuracy (%) per language, trained on English only

| Model | en | fr | es | de | el | bg | ru | tr | ar | vi | th | zh | hi | sw | ur | Avg | Avg non-en |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Majority | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 |
| Overlap-LR | 45.7 | 43.0 | 45.0 | 42.1 | 42.1 | 42.2 | 40.1 | 40.4 | 39.6 | 45.3 | 37.2 | 45.1 | 41.4 | 42.4 | 39.7 | 42.1 | 41.8 |
| TF-IDF-LR | 59.2 | 43.7 | 46.5 | 41.4 | 40.9 | 42.6 | 38.9 | 39.3 | 38.8 | 44.1 | 37.0 | 44.0 | 40.9 | 41.0 | 39.0 | 42.5 | 41.3 |
| mBERT (n=3 seeds) | 72.8±0.9 | 67.1±0.3 | 68.6±0.1 | 66.5±0.4 | 62.9±0.3 | 64.6±0.2 | 64.8±0.3 | 59.0±1.4 | 60.9±0.9 | 64.6±0.7 | 44.7±0.8 | 64.6±0.6 | 58.2±1.3 | 48.7±1.0 | 56.0±1.0 | 61.6±0.3 | 60.8 |
| XLM-R (n=3 seeds) | 75.8±0.7 | 71.0±0.3 | 71.9±0.3 | 68.8±0.7 | 68.1±0.7 | 70.4±0.9 | 68.0±0.5 | 66.2±0.3 | 65.2±1.0 | 68.5±0.4 | 64.3±0.8 | 66.4±1.5 | 63.4±0.6 | 60.1±0.7 | 60.6±1.0 | 67.2±0.6 | 66.6 |

## T2 - XLM-R vs mBERT (seed 42): paired bootstrap (5000 resamples) and exact McNemar, test set n=5010

| lang | XLM-R acc [95% CI] | mBERT acc | diff [95% CI] | p (bootstrap) | p (McNemar) |
|---|---|---|---|---|---|
| en | 75.5 [74.3, 76.6] | 72.2 | +3.3 [+2.1, +4.5] | 0.0000 | 0.0000 |
| fr | 71.3 [70.0, 72.5] | 67.1 | +4.1 [+2.8, +5.4] | 0.0000 | 0.0000 |
| es | 71.9 [70.7, 73.2] | 68.6 | +3.4 [+2.1, +4.6] | 0.0000 | 0.0000 |
| de | 68.3 [66.9, 69.6] | 66.0 | +2.2 [+0.9, +3.6] | 0.0012 | 0.0011 |
| el | 68.0 [66.7, 69.2] | 62.8 | +5.1 [+3.7, +6.6] | 0.0000 | 0.0000 |
| bg | 70.5 [69.2, 71.8] | 64.7 | +5.8 [+4.4, +7.2] | 0.0000 | 0.0000 |
| ru | 67.5 [66.1, 68.7] | 64.4 | +3.1 [+1.7, +4.4] | 0.0000 | 0.0000 |
| tr | 66.3 [65.0, 67.5] | 60.0 | +6.3 [+4.8, +7.7] | 0.0000 | 0.0000 |
| ar | 64.9 [63.6, 66.2] | 61.3 | +3.5 [+2.1, +5.0] | 0.0000 | 0.0000 |
| vi | 68.1 [66.9, 69.4] | 65.3 | +2.8 [+1.5, +4.2] | 0.0000 | 0.0000 |
| th | 63.7 [62.4, 65.0] | 44.0 | +19.7 [+18.0, +21.3] | 0.0000 | 0.0000 |
| zh | 65.6 [64.3, 67.0] | 65.3 | +0.4 [-0.9, +1.7] | 0.6048 | 0.6171 |
| hi | 62.8 [61.4, 64.2] | 58.1 | +4.7 [+3.3, +6.1] | 0.0000 | 0.0000 |
| sw | 59.8 [58.4, 61.1] | 49.5 | +10.3 [+8.6, +12.0] | 0.0000 | 0.0000 |
| ur | 59.9 [58.5, 61.2] | 56.6 | +3.2 [+1.8, +4.7] | 0.0000 | 0.0000 |

Welch t-test on the 3+3 per-seed 15-language average accuracies: XLM-R 67.25 vs mBERT 61.61, t=14.14, p=0.0014.

## T3 - Correlation of the zero-shot gap (points below English) with language properties

| model | predictor | Pearson r | Spearman rho | n langs |
|---|---|---|---|---|
| XLM-R | typological distance | 0.39 (p=0.166) | 0.42 (p=0.136) | 14 |
| XLM-R | subword fertility | 0.07 (p=0.824) | 0.22 (p=0.455) | 14 |
| mBERT | typological distance | 0.12 (p=0.676) | 0.37 (p=0.193) | 14 |
| mBERT | subword fertility | -0.15 (p=0.600) | 0.17 (p=0.563) | 14 |

## T3b - Language properties and XLM-R accuracy

| lang | name | family | script | order | morph | typ. dist. | tok/char | acc | gap |
|---|---|---|---|---|---|---|---|---|---|
| en | English | Germanic | Latin | SVO | analytic | 0.00 | 0.274 | 75.8 | - |
| fr | French | Romance | Latin | SVO | fusional | 0.50 | 0.281 | 71.0 | 4.8 |
| es | Spanish | Romance | Latin | SVO | fusional | 0.50 | 0.266 | 71.9 | 3.9 |
| de | German | Germanic | Latin | V2 | fusional | 0.50 | 0.252 | 68.8 | 7.0 |
| el | Greek | Hellenic | Greek | SVO | fusional | 0.75 | 0.290 | 68.1 | 7.7 |
| bg | Bulgarian | Slavic | Cyrillic | SVO | fusional | 0.75 | 0.283 | 70.4 | 5.4 |
| ru | Russian | Slavic | Cyrillic | SVO | fusional | 0.75 | 0.280 | 68.0 | 7.9 |
| tr | Turkish | Turkic | Latin | SOV | agglutinative | 0.75 | 0.260 | 66.2 | 9.6 |
| ar | Arabic | Semitic | Arabic | VSO | fusional | 1.00 | 0.326 | 65.2 | 10.6 |
| vi | Vietnamese | Austroasiatic | Latin | SVO | analytic | 0.25 | 0.285 | 68.5 | 7.4 |
| th | Thai | Kra-Dai | Thai | SVO | analytic | 0.50 | 0.271 | 64.3 | 11.5 |
| zh | Chinese | Sino-Tibetan | Han | SVO | analytic | 0.50 | 0.682 | 66.4 | 9.4 |
| hi | Hindi | Indo-Aryan | Devanagari | SOV | fusional | 1.00 | 0.306 | 63.4 | 12.4 |
| sw | Swahili | Bantu | Latin | SVO | agglutinative | 0.50 | 0.266 | 60.1 | 15.7 |
| ur | Urdu | Indo-Aryan | Arabic | SOV | fusional | 1.00 | 0.298 | 60.6 | 15.2 |

Mean XLM-R gap by group:

| feature | value | mean gap (pts) | n |
|---|---|---|---|
| morph | agglutinative | 12.7 | 2 |
| morph | analytic | 9.4 | 3 |
| morph | fusional | 8.3 | 9 |
| order | SOV | 12.4 | 3 |
| order | SVO | 8.2 | 9 |
| order | V2 | 7.0 | 1 |
| order | VSO | 10.6 | 1 |
| script | Latin | 8.1 | 6 |
| script | non-Latin | 10.0 | 8 |

## T4 - Translate-test (Marian opus-mt -> English, then English XLM-R) vs direct zero-shot

| lang | zero-shot | translate-test | diff [95% CI] | p |
|---|---|---|---|---|
| de | 68.3 | 70.8 | +2.5 [+1.4, +3.7] | 0.0004 |
| ru | 67.5 | 67.5 | +0.0 [-1.2, +1.2] | 1.0000 |
| zh | 65.6 | 67.2 | +1.6 [+0.4, +2.8] | 0.0108 |
| ar | 64.9 | 67.2 | +2.3 [+1.0, +3.6] | 0.0004 |
| tr | 66.3 | 68.5 | +2.2 [+0.9, +3.5] | 0.0008 |
| hi | 62.8 | 57.9 | -4.9 [-6.2, -3.6] | 0.0000 |

## T5 - Ablation: number of English training pairs (XLM-R, seed 42, 2 epochs)

| train pairs | en | avg non-en | gap (en - avg) |
|---|---|---|---|
| 2000 | 36.3 | 36.1 | 0.2 |
| 5000 | 57.4 | 52.4 | 5.0 |
| 20000 | 75.5 | 66.3 | 9.2 |
| 50000 | 79.7 | 69.6 | 10.2 |

## T6 - Ablation: freezing and encoder choice (seed 42)

| setting | en | avg non-en | trainable params | train min |
|---|---|---|---|---|
| none (full fine-tuning) | 75.5 | 66.3 | 278M | 6.1 |
| freeze embeddings | 75.4 | 67.4 | 86M | 5.4 |
| freeze embeddings + 6 lower layers | 73.1 | 64.4 | 43M | 3.8 |
| mBERT, full fine-tuning | 72.2 | 61.0 | 178M | 5.4 |

Paired bootstrap vs full fine-tuning, pooled over the 14 non-English test sets:

| run | diff (acc points) [95% CI] | p |
|---|---|---|
| xlmr-freeze-emb | +1.09 [+0.83, +1.35] | 0.0000 |
| xlmr-freeze-l6 | -1.89 [-2.20, -1.60] | 0.0000 |

## T7 - Source-language study: train on language X (machine-translated XNLI train), test on all (accuracy %)

| train \ test | en | fr | es | de | el | bg | ru | tr | ar | vi | th | zh | hi | sw | ur | avg others |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 75.5 | 71.3 | 71.9 | 68.3 | 68.0 | 70.5 | 67.5 | 66.3 | 64.9 | 68.1 | 63.7 | 65.6 | 62.8 | 59.8 | 59.9 | 66.3 |
| de | 69.5 | 67.0 | 67.9 | 65.9 | 66.5 | 66.7 | 64.9 | 64.3 | 62.8 | 65.6 | 62.6 | 65.4 | 62.3 | 58.4 | 59.7 | 64.5 |
| ru | 73.2 | 69.7 | 71.0 | 68.3 | 68.8 | 68.6 | 67.4 | 66.5 | 65.4 | 68.6 | 65.7 | 67.2 | 64.7 | 61.7 | 62.4 | 67.3 |
| zh | 72.5 | 67.3 | 68.5 | 65.5 | 66.3 | 67.0 | 64.7 | 64.1 | 64.2 | 67.2 | 65.3 | 67.3 | 61.5 | 60.1 | 60.0 | 65.3 |
| ar | 72.8 | 68.7 | 70.2 | 68.1 | 67.6 | 69.4 | 66.4 | 66.2 | 64.9 | 67.3 | 65.6 | 66.2 | 63.8 | 60.9 | 61.3 | 66.8 |
| sw | 53.7 | 51.2 | 51.8 | 51.6 | 50.7 | 52.1 | 50.2 | 49.4 | 49.3 | 50.8 | 50.1 | 50.8 | 47.8 | 48.0 | 46.1 | 50.4 |


All rows use lr 3e-5 except zh (lr 2e-5): zh at 3e-5 failed to converge twice (seeds 42 and 43: loss stayed ~1.10, English dev acc 41% / 33%, test avg 38.2% / 33.3%; runs `xlmr-src-zh`, `xlmr-src-zh-seed43`). The data was checked (balanced, non-empty), so this is an optimisation failure, not a property of Chinese. The sw row is also degraded (English dev acc 55.6% after 2 epochs), likely because of noisier machine-translated Swahili training data; the lr mismatch for zh is a confound.
## T8 - Learning-rate grid (10k English pairs, 2 epochs, English dev accuracy %)

| lr | XLM-R | mBERT |
|---|---|---|
| 1e-05 | 61.97 | - |
| 2e-05 | 67.75 | 69.44 |
| 3e-05 | 69.28 | 69.52 |
| 5e-05 | 67.07 | 69.04 |

Full 20k-pair runs: lr 2e-5 -> avg 65.6%, lr 3e-5 -> avg 66.9% (pooled paired bootstrap diff +1.30 pts, 95% CI [+1.05, +1.55], p=0.0000).
