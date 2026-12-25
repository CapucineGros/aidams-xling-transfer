# Zero-Shot Cross-Lingual Transfer for Natural Language Inference on XNLI

*Technical report, NLP final project, option 3. Code, tables and logs: see the repository (`README.md`, `results/`).*

## 1. Abstract

We study zero-shot cross-lingual transfer for natural language inference. Multilingual encoders are fine-tuned on English data only and evaluated on the XNLI test sets of 15 languages, with all model selection done on English dev data. Under a reduced compute budget (20,000 training pairs, 2 epochs, one laptop), XLM-R base reaches 67.2% average accuracy over 15 languages (three seeds), against 61.6% for mBERT (Welch p = 0.001) and 42.5% for the best non-neural baseline. The gap to English ranges from 4 to 16 points and is largest for Swahili and Urdu. A coarse typological distance and tokenizer fertility do not correlate significantly with this gap (n = 14). Ablations on training size, freezing, source language and translate-test show that freezing the embeddings costs no accuracy, that translate-test helps for four of six tested languages and hurts for Hindi, and that fine-tuning is sensitive to the learning rate for some source languages. A categorization of all 24,854 errors of the main model shows that 46% are transfer-induced, meaning the English model was right on the same item, and that this share rises from 38% for Spanish to 58% for Swahili.

## 2. Introduction

Most of the world's languages have little or no labelled data for any given task. Multilingual pretrained encoders offer a shortcut: fine-tune on a task in a high-resource language, typically English, and apply the model directly to other languages. This is called zero-shot cross-lingual transfer. It is attractive in practice, but how well it works, for which languages, and why, remain open questions.

We study the question on XNLI, a natural language inference benchmark with parallel test sets in 15 languages. Because the test items are identical across languages up to translation, accuracy differences between languages isolate the effect of language, and paired statistical tests are possible. Our research questions are:

- **RQ1.** How large is the transfer gap relative to English, and how do XLM-R and mBERT compare?
- **RQ2.** Is the gap related to typological distance from English or to tokenizer fertility?
- **RQ3.** How do training size, freezing, the choice of source language and translate-test change the picture?
- **RQ4.** What kinds of errors does the model make, and which are due to transfer rather than to the task itself?

We make three methodological choices to keep the conclusions honest. Model selection uses English dev data only, so the setting is truly zero-shot. Differences between models are tested on the same items. Only runs that were actually executed are reported.

## 3. Related Work

**Benchmark and data.** XNLI (Conneau et al., 2018) extends MNLI (Williams et al., 2018) with human-translated dev and test sets in 15 languages. XTREME (Hu et al., 2020) places cross-lingual NLI among a wider suite of transfer tasks.

**Multilingual encoders.** mBERT (Devlin et al., 2019) is trained on Wikipedia in about 100 languages without any cross-lingual objective. Pires et al. (2019) and Wu and Dredze (2019) show that it transfers surprisingly well across languages, with the quality depending on the language pair. XLM-R (Conneau et al., 2020) scales masked language modelling to CommonCrawl data in 100 languages and, in the original paper, improves over mBERT on XNLI. Conneau and Lample (2019) add explicit cross-lingual objectives to pretraining.

**What drives transfer.** K et al. (2020) find that shared vocabulary matters less than expected for mBERT and that depth of the network and similarity of word order matter more. Lauscher et al. (2020) report that transfer performance relates to typological similarity and to pretraining data size, and that few-shot target data helps. Artetxe et al. (2020) argue that transfer works without shared subwords. Our correlation analysis (RQ2) can be read against this literature, but with only 14 languages and coarse features it has low power.

**Translation-based alternatives.** Translate-test and translate-train are strong baselines in XNLI and XTREME. We use OPUS-MT models (Tiedemann and Thottingal, 2020) for translate-test.

**Annotation artifacts.** Poliak et al. (2018) show that hypothesis-only models beat chance on NLI, and McCoy et al. (2019) show that models can rely on lexical overlap heuristics. These motivate our hypothesis-only TF-IDF baseline and our overlap-based error categories.

**Statistics and optimisation.** Berg-Kirkpatrick et al. (2012) argue for significance testing in NLP, which we follow with bootstrap and McNemar tests. We fine-tune with AdamW (Loshchilov and Hutter, 2019) using the Transformers library (Wolf et al., 2020).

## 4. Methodology

### 4.1 Data and preprocessing

XNLI dev (2,490 pairs) and test (5,010 pairs) are available in en, fr, es, de, el, bg, ru, tr, ar, vi, th, zh, hi, sw and ur. Both are class-balanced (test: 1,670 per class) and parallel across languages, with matching item ids. English training data is a class-balanced 99,999-pair subsample of the XNLI English training set (MNLI); experiments use 20,000 pairs unless noted. For the source-language study we also use the machine-translated training sets released with XNLI for de, ru, zh, ar and sw, with the same ids as the English subsample. Preprocessing applies NFKC normalisation, removes control characters, collapses whitespace, and validates that both texts are non-empty. Inputs are truncated to 128 subword tokens.

### 4.2 Models

The main model is `xlm-roberta-base` (278M parameters). The comparison model is `bert-base-multilingual-cased` (178M). Both use our own head on the first-token representation: Dropout(0.1), Linear(h, h), Tanh, Dropout(0.1), Linear(h, 3). The encoder's own pooler is not used. Baselines are (i) the majority class, (ii) logistic regression on language-agnostic overlap and length features, and (iii) logistic regression on hypothesis TF-IDF plus the overlap features.

### 4.3 Training and implementation

Training uses AdamW with weight decay 0.01 (not applied to bias and LayerNorm), 10% linear warmup followed by linear decay, gradient clipping at 1.0, batch size 32, two epochs and fp32 on Apple MPS. The best epoch is chosen by English dev accuracy. The learning rate was chosen on a grid over {1e-5, 2e-5, 3e-5, 5e-5} using 10k English pairs and English dev accuracy (Table 1); 3e-5 won for both models (XLM-R 69.28, mBERT 69.52).

| lr | XLM-R dev-en | mBERT dev-en |
|---|---|---|
| 1e-5 | 61.97 | - |
| 2e-5 | 67.75 | 69.44 |
| 3e-5 | 69.28 | 69.52 |
| 5e-5 | 67.07 | 69.04 |

*Table 1. Learning-rate grid (10k pairs, 2 epochs). mBERT at 1e-5 was not run.*

The code is in `src/` and `models/`; 21 unit tests cover preprocessing, the baselines, a tiny-BERT forward pass with padding and gradients, freezing, metrics, bootstrap and McNemar tests, and typology features. Evaluation, statistics and experiment scripts are in `scripts/`.

### 4.4 Evaluation and statistics

We report accuracy and macro-F1 per language. Confidence intervals come from bootstrap resampling of test items (5,000 resamples). Two systems evaluated on the same items are compared with a paired bootstrap and an exact McNemar test. Seed variation is summarised as mean ± standard deviation over seeds 42, 43 and 44, and compared with a Welch t-test. Typological distance is the share of disagreeing features among language family, script, word order and morphological type, relative to English; this is a deliberately coarse measure. Tokenizer fertility is the number of subword tokens per character.

## 5. Experiments

### 5.1 Main results and baselines

| Model | en | fr | es | de | el | bg | ru | tr | ar | vi | th | zh | hi | sw | ur | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Majority | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 | 33.3 |
| Overlap-LR | 45.7 | 43.0 | 45.0 | 42.1 | 42.1 | 42.2 | 40.1 | 40.4 | 39.6 | 45.3 | 37.2 | 45.1 | 41.4 | 42.4 | 39.7 | 42.1 |
| TF-IDF-LR | 59.2 | 43.7 | 46.5 | 41.4 | 40.9 | 42.6 | 38.9 | 39.3 | 38.8 | 44.1 | 37.0 | 44.0 | 40.9 | 41.0 | 39.0 | 42.5 |
| mBERT | 72.8 | 67.1 | 68.6 | 66.5 | 62.9 | 64.6 | 64.8 | 59.0 | 60.9 | 64.6 | 44.7 | 64.6 | 58.2 | 48.7 | 56.0 | 61.6 |
| XLM-R | 75.8 | 71.0 | 71.9 | 68.8 | 68.1 | 70.4 | 68.0 | 66.2 | 65.2 | 68.5 | 64.3 | 66.4 | 63.4 | 60.1 | 60.6 | 67.2 |

*Table 2. Test accuracy (%) per language, trained on 20k English pairs. Neural rows are means over three seeds; standard deviations are 0.3 to 1.5 points and are listed in `results/tables.md` (T1). Average over all 15 languages: XLM-R 67.2 ± 0.6, mBERT 61.6 ± 0.3.*

![Per-language accuracy](../results/figures/per_language.png)

XLM-R outperforms mBERT on average by 5.6 points (per-seed averages: XLM-R 66.9, 68.0, 66.8; mBERT 61.7, 61.3, 61.8; Welch t = 14.1, p = 0.0014). On seed 42, a paired bootstrap and an exact McNemar test agree that XLM-R is significantly better on 14 of 15 languages; the exception is Chinese (+0.4, 95% CI [-0.9, +1.7], p = 0.60). The largest differences are Thai (+19.7) and Swahili (+10.3). The hypothesis-only TF-IDF baseline reaches 59.2% on English, consistent with annotation artifacts reported for NLI (Poliak et al., 2018), but falls to chance-like accuracy on other languages because its vocabulary does not transfer. The neural models are far above both baselines in all languages.

### 5.2 Gap to English and language properties

The XLM-R gap to English ranges from 3.9 points (Spanish) to 15.7 (Swahili); Urdu (15.2) and Hindi (12.4) follow. The Pearson correlation of the gap with typological distance is r = 0.39 (p = 0.17, n = 14) for XLM-R and 0.12 (p = 0.68) for mBERT; with fertility it is 0.07 (p = 0.82) and -0.15 (p = 0.60). None is significant. Grouped means point in the expected direction (SOV languages 12.4 points below English against 8.2 for SVO; non-Latin scripts 10.0 against 8.1 for Latin), but groups contain 1 to 9 languages and the effects are not tested. Chinese has a fertility of 0.68 tokens per character against 0.25 to 0.33 for most languages, yet a moderate gap (9.4), a point against fertility as an explanation. We conclude that, in our data, these simple features do not explain the gap; with 14 points and coarse features, we cannot rule out a moderate relationship.

![Gap versus typological distance](../results/figures/gap_vs_distance.png)

### 5.3 Ablation 1: training size

| English pairs | en | avg non-en | gap |
|---|---|---|---|
| 2,000 | 36.3 | 36.1 | 0.2 |
| 5,000 | 57.4 | 52.4 | 5.0 |
| 20,000 | 75.5 | 66.3 | 9.2 |
| 50,000 | 79.7 | 69.6 | 10.2 |

*Table 3. XLM-R, seed 42, 2 epochs.*

![Training-size ablation](../results/figures/size_ablation.png)

Accuracy grows steadily with data, and the gap to English widens slowly with it (9.2 to 10.2 points from 20k to 50k), so more English data helps English slightly more than the other languages. At 2,000 pairs training had barely started (English accuracy 36.3%, 126 optimisation steps), so this point reflects under-training at a fixed number of epochs, not a property of low-resource transfer. All runs are single-seed.

### 5.4 Ablation 2: freezing

| Setting | en | avg non-en | trainable parameters |
|---|---|---|---|
| Full fine-tuning | 75.5 | 66.3 | 278M |
| Freeze embeddings | 75.4 | 67.4 | 86M |
| Freeze embeddings and lower 6 layers | 73.1 | 64.4 | 43M |

*Table 4. XLM-R, seed 42.*

Freezing the embedding matrix, which holds about two thirds of the parameters, did not hurt English and improved the pooled non-English accuracy by 1.09 points (paired bootstrap 95% CI [+0.83, +1.35]). A plausible reading is that leaving the multilingual embeddings untouched keeps representations of non-English tokens aligned with English ones, but we did not test this mechanism. Freezing six layers as well costs 1.89 points (CI [-2.20, -1.60]). The intervals reflect test-set sampling only, not seed variation, which is about 0.6 points for the average, so the freezing effects are small relative to seed noise for the first setting and clearer for the second.

### 5.5 Ablation 3: source language

| train \ test | en | fr | de | ru | zh | ar | hi | sw | avg others |
|---|---|---|---|---|---|---|---|---|---|
| en (original) | 75.5 | 71.3 | 68.3 | 67.5 | 65.6 | 64.9 | 62.8 | 59.8 | 66.3 |
| de (MT) | 69.5 | 67.0 | 65.9 | 64.9 | 65.4 | 62.8 | 62.3 | 58.4 | 64.5 |
| ru (MT) | 73.2 | 69.7 | 68.3 | 67.4 | 67.2 | 65.4 | 64.7 | 61.7 | 67.3 |
| zh (MT, lr 2e-5) | 72.5 | 67.3 | 65.5 | 64.7 | 67.3 | 64.2 | 61.5 | 60.1 | 65.3 |
| ar (MT) | 72.8 | 68.7 | 68.1 | 66.4 | 66.2 | 64.9 | 63.8 | 60.9 | 66.8 |
| sw (MT) | 53.7 | 51.2 | 51.6 | 50.2 | 50.8 | 49.3 | 47.8 | 48.0 | 50.4 |

*Table 5. XLM-R, seed 42, 20k pairs, test accuracy (a subset of columns; full matrix in `results/tables.md`, T7). "avg others" excludes the training language.*

![Source-language matrix](../results/figures/source_matrix.png)

Training on Russian, Arabic or Chinese transfers about as well as training on English (average 65.3 to 67.3 against 66.3); the differences of one point are comparable to the seed standard deviation (0.6), so we do not claim a ranking among them. Training on German is lower (64.5) and on Swahili much lower (50.4). Two caveats limit this study. First, non-English training sets are machine-translated, so source language is confounded with translation quality; the weak Swahili result, with English dev accuracy of only 55.6% after two epochs, is probably due partly to noisy training data. Second, Chinese training at the shared learning rate of 3e-5 **failed to converge in two attempts** (seed 42: English dev 40.9%, test average 38.2%; seed 43: 33.3% throughout; loss stayed at about 1.10). The data were checked and are balanced and non-empty, so this is an optimisation failure and not evidence about Chinese. At lr 2e-5 the same configuration trains normally, and this run is shown in the table. The mismatch in learning rate is a confound.

### 5.6 Translate-test

| Language | zero-shot | translate-test | difference [95% CI] | p |
|---|---|---|---|---|
| de | 68.3 | 70.8 | +2.5 [+1.4, +3.7] | 0.0004 |
| ru | 67.5 | 67.5 | +0.0 [-1.2, +1.2] | 1.00 |
| zh | 65.6 | 67.2 | +1.6 [+0.4, +2.8] | 0.011 |
| ar | 64.9 | 67.2 | +2.3 [+1.0, +3.6] | 0.0004 |
| tr | 66.3 | 68.5 | +2.2 [+0.9, +3.5] | 0.0008 |
| hi | 62.8 | 57.9 | -4.9 [-6.2, -3.6] | <0.0001 |

*Table 6. Test sets translated to English with OPUS-MT (greedy decoding), then classified by the English-trained XLM-R (seed 42).*

Translating the test set into English helps for German, Chinese, Arabic and Turkish, does not change Russian, and hurts Hindi by 4.9 points. We did not evaluate translation quality, but the Hindi result is consistent with a weaker Hindi to English model; the other direction, that translation errors on short hypotheses flip labels, is also plausible. Greek and Swahili could not be tested, because no OPUS-MT model to English exists for them on the hub. The OPUS-MT repositories only provide legacy `pytorch_model.bin` weights on their main branch; to avoid loading untrusted serialised code we used the `safetensors` conversions proposed by the official conversion bot account.

### 5.7 Learning rate

In the full 20k-pair runs, lr 3e-5 gives 66.9% average accuracy against 65.6% for lr 2e-5 (pooled paired bootstrap difference +1.30, CI [+1.05, +1.55]). Together with the failed Chinese-source run at 3e-5, this shows that the best learning rate depends on the setting, and that we selected it on English dev data of one setting only.

## 6. Error Analysis

We analyse every error of the main XLM-R model (seed 42): 24,854 errors over 15 languages and 5,010 test items each, an overall error rate of 33.1%. Because test items are parallel, we attach to each error the English version of the pair and categorize it with rules applied to the English text. Categories are not exclusive in nature; each error is assigned to the first matching category in the order listed.

### 6.1 Error categories

| Category | Errors | Share of errors | Error rate within category |
|---|---|---|---|
| other (no rule matched) | 9,796 | 39.4% | 39.2% |
| negation in hypothesis | 4,066 | 16.4% | 23.8% |
| quantifier / comparison | 3,584 | 14.4% | 33.6% |
| low overlap (paraphrase, world knowledge) | 3,083 | 12.4% | 33.6% |
| number / quantity mismatch | 2,330 | 9.4% | 30.3% |
| high lexical overlap | 1,831 | 7.4% | 36.2% |
| long premise (over 35 words) | 164 | 0.7% | 33.1% |

*Table 7. Linguistic categories of the 24,854 errors.*

The largest bucket is "other" (39%), which means our rules explain a minority of the errors; the categories are heuristics and the dominant failure mode, general semantic difficulty, is not captured by them. The error rate for negated hypotheses (23.8%) is well below the overall rate (33.1%). This is consistent with negation words being an annotation artifact that signals contradiction (Poliak et al., 2018): a plausible reading is that the model gets such items right partly through this shortcut. We did not test this directly, for instance by breaking the negation errors down by predicted class. Quantifier and comparison items (33.6%), low-overlap paraphrases (33.6%) and high-overlap items (36.2%) are close to or above the average.

### 6.2 Confusion structure

| gold \ predicted | entailment | neutral | contradiction |
|---|---|---|---|
| entailment | - | 8,626 | 3,821 |
| neutral | 1,589 | - | 4,190 |
| contradiction | 1,172 | 5,456 | - |

*Table 8. Confusion of all errors.*

Gold entailment predicted as neutral is the most frequent error (8,626, 35% of errors), followed by contradiction predicted as neutral (5,456). The model is conservative: it prefers "neutral" when it cannot verify the relation. Neutral items are rarely mislabelled as entailment (1,589).

### 6.3 Shared versus transfer-induced errors

An error is *shared* if the model is also wrong on the English version of the same item and *transfer-induced* if it is right in English.

| Language | errors | shared | transfer-induced | transfer share |
|---|---|---|---|---|
| en | 1,229 | 1,229 | 0 | 0% |
| es | 1,406 | 876 | 530 | 38% |
| fr | 1,439 | 835 | 604 | 42% |
| de | 1,589 | 907 | 682 | 43% |
| ru | 1,630 | 829 | 801 | 49% |
| zh | 1,722 | 853 | 869 | 50% |
| ar | 1,760 | 856 | 904 | 51% |
| th | 1,819 | 874 | 945 | 52% |
| hi | 1,865 | 888 | 977 | 52% |
| ur | 2,011 | 869 | 1,142 | 57% |
| sw | 2,016 | 844 | 1,172 | 58% |

*Table 9. Selected languages; all 15 are in `results/error_analysis.md`.*

Overall 46.4% of errors are transfer-induced. The number of shared errors is nearly constant across languages (about 830 to 910 for non-English languages), while the transfer-induced part grows with distance from English. This is a useful decomposition: the gap between languages is almost entirely this transfer-induced component. Note that the shared count is lower than the English error count (1,229), because the model also often fixes English errors by chance in another language.

We also compared the category mix of transfer-induced errors for near languages (fr, es, de, bg, ru, el) and far languages (th, sw, ur, hi, ar, zh, tr, vi). The mixes are almost identical (for instance, negation 15.6% vs 16.7%, number 7.5% vs 7.4%). Transfer therefore degrades performance broadly across item types; it does not produce a distinctive error type that our categories could detect.

### 6.4 Qualitative examples

Texts below are in the target language; the English original is given in italics.

- **Negation as a contradiction cue (fr, entailment predicted as contradiction, shared).** *Premise: "Ogle wrenched it free, with an oath." Hypothesis: "Ogle did not stay quiet when he wrenched it free."* The premise implies the hypothesis, but the negated hypothesis triggers a contradiction prediction.
- **Numbers (hi, neutral predicted as contradiction, transfer-induced).** *"80% of participants will report increased conflict resolution skills." / "There were over 100 individual participants."* The two numbers are about different things; the model treats different numbers as a conflict. A model that cannot link numerals to what they count fails here.
- **Numbers (th, contradiction predicted as neutral, shared).** *"We still have more than $200,000 left to raise" / "We have reached our goal, going over $17,380!"* This requires reasoning over amounts and goals.
- **Comparison (ar, entailment predicted as contradiction, transfer-induced).** *"Postal density appears to be a more important driver of unit street delivery costs than volume" / "Postal density impacts delivery costs more than volume."* The comparative construction is hard to map across the languages.
- **World knowledge and paraphrase (zh, entailment predicted as neutral, shared).** *"Please do not slide on to our lapsed donor list." / "It would be a shame if you stopped donating."* This needs pragmatic inference that the model does not make.
- **Quantifier (th, neutral predicted as contradiction, transfer-induced).** *"The group meets monthly to discuss..." / "Many group members think that monthly meetings are unnecessary."* The hypothesis introduces an opinion that the premise neither supports nor denies, which the model confuses with contradiction.
- **Possible noise (ar, contradiction predicted as neutral, transfer-induced).** *"...celebration of democracy..." / "The purpose of the inauguration is to celebrate the dictatorships of the world."* The model's "neutral" is arguably a failure to notice the antonym democracy versus dictatorship.

### 6.5 Failure modes

1. **Shortcut reliance.** Lexical cues such as negation drive predictions in all languages, as in English.
2. **Conservative neutral bias.** Entailments that need paraphrase, world knowledge or multi-step reasoning are labelled neutral, the dominant error.
3. **Numeric and quantifier reasoning.** Number mismatch and comparatives lead to false contradictions.
4. **Distance-dependent degradation.** Transfer errors increase with distance, and affect all item types similarly, which points to weaker representations in the lower-resource languages and not to a specific linguistic phenomenon.

## 7. Discussion

**Insights.** Zero-shot transfer works well: trained on English alone, XLM-R is within 4 to 16 points of its English accuracy in all 14 other languages. Where a gap exists, our decomposition shows that it comes from errors that the model does not make in English, while the errors it makes in English are mostly preserved. XLM-R is clearly better than mBERT, especially for Thai and Swahili. Freezing the embeddings is cheap and does not hurt. Translate-test is a competitive alternative for several languages but not a universal one.

**Limitations.** (i) Reduced scale: 20k pairs and two epochs, so absolute accuracies are well below published full-scale numbers and conclusions may not hold at full scale. (ii) Ablations use a single seed; the seed standard deviation of the average is about 0.6 points, which is comparable to some of the effects we discuss. The bootstrap intervals measure test-set variation only. (iii) The typological distance uses four coarse features and 14 languages, so the correlation analysis has low power. (iv) The source-language study uses machine-translated training data and unequal learning rates. (v) The error categories are rule-based heuristics applied to English text, and 39% of the errors fall in no category. (vi) Translate-test used greedy decoding and was not evaluated for Greek and Swahili. (vii) The learning rate was tuned on English dev only, in the English-source setting.

**Ethical considerations.** XNLI test sets are translations of English text, so they reflect English-centric content and translationese, and results may overestimate performance on naturally written text in these languages. The 15 languages cover a small part of the world's languages, and the best-performing ones are the high-resource ones; claims about "cross-lingual" ability should not be generalised to low-resource languages. NLI models inherit annotation artifacts and social biases from their training data and should not be used for high-stakes decisions about people. The demo shows its confidence and an occlusion-based explanation, but occlusion is only a rough proxy for what the model uses. Training on a laptop for a few minutes per run keeps the energy cost small, but the full study required about 25 neural training runs.

## 8. Conclusion and Future Work

Fine-tuning on English only is enough for XLM-R to reach 67.2% average accuracy on XNLI across 15 languages, a significant improvement over mBERT (61.6%), with larger gaps for Swahili and Urdu. Simple language properties did not explain the gap in our data; error analysis shows that the gap consists of transfer-induced errors that spread across all item types. Future work should repeat the main comparisons at full scale with more seeds, tune the learning rate for each source language, use richer typological features, evaluate translate-train and adapter-based methods, and replace our rule-based error categories with human annotation.

## References

- Artetxe, M., Ruder, S., Yogatama, D. (2020). On the cross-lingual transferability of monolingual representations. *ACL*.
- Berg-Kirkpatrick, T., Burkett, D., Klein, D. (2012). An empirical investigation of statistical significance in NLP. *EMNLP*.
- Conneau, A., Lample, G. (2019). Cross-lingual language model pretraining. *NeurIPS*.
- Conneau, A., Rinott, R., Lample, G., Williams, A., Bowman, S., Schwenk, H., Stoyanov, V. (2018). XNLI: Evaluating cross-lingual sentence representations. *EMNLP*.
- Conneau, A., Khandelwal, K., Goyal, N., et al. (2020). Unsupervised cross-lingual representation learning at scale. *ACL*.
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL*.
- Hu, J., Ruder, S., Siddhant, A., Neubig, G., Firat, O., Johnson, M. (2020). XTREME: A massively multilingual multi-task benchmark for evaluating cross-lingual generalisation. *ICML*.
- K, K., Wang, Z., Mayhew, S., Roth, D. (2020). Cross-lingual ability of multilingual BERT: An empirical study. *ICLR*.
- Lauscher, A., Ravishankar, V., Vulić, I., Glavaš, G. (2020). From zero to hero: On the limitations of zero-shot cross-lingual transfer with multilingual transformers. *EMNLP*.
- Loshchilov, I., Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- McCoy, R. T., Pavlick, E., Linzen, T. (2019). Right for the wrong reasons: Diagnosing syntactic heuristics in natural language inference. *ACL*.
- Pires, T., Schlinger, E., Garrette, D. (2019). How multilingual is multilingual BERT? *ACL*.
- Poliak, A., Naradowsky, J., Haldar, A., Rudinger, R., Van Durme, B. (2018). Hypothesis only baselines in natural language inference. *\*SEM*.
- Tiedemann, J., Thottingal, S. (2020). OPUS-MT: Building open translation services for the world. *EAMT*.
- Williams, A., Nangia, N., Bowman, S. (2018). A broad-coverage challenge corpus for sentence understanding through inference. *NAACL*.
- Wolf, T., Debut, L., Sanh, V., et al. (2020). Transformers: State-of-the-art natural language processing. *EMNLP (System Demonstrations)*.
- Wu, S., Dredze, M. (2019). Beto, Bentz, Becas: The surprising cross-lingual effectiveness of BERT. *EMNLP*.

## Appendix A. Reproduction

All numbers in this report are produced by `scripts/analyze.py` and `scripts/error_analysis.py` from the runs in `results/runs/`. Commands are in the README. Hardware: Apple M4 Max, 64 GB, PyTorch MPS, fp32; one 20k-pair XLM-R run takes about 6 minutes.

## Appendix B. Runs that failed or were repeated

- `xlmr-src-zh` (lr 3e-5, seed 42) and `xlmr-src-zh-seed43` (lr 3e-5, seed 43): did not converge. Kept in `results/runs/` and reported above.
- `xlmr-lr2e-5`: first main run, before the learning-rate grid; kept as a hyperparameter data point.
- `xlmr-size2000`: training barely started at 126 steps; reported as is.
