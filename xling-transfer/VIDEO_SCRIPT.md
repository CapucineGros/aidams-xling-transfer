# Video script (target: 12 minutes, limit 10–15)

Speak at about 130 words per minute. Rewrite the lines in your own words: you will be asked to explain the project, and a script you have not made yours is easy to spot. Every number below comes from `results/tables.md` and `results/error_analysis.md`.

**Before recording:** run `streamlit run app.py` and check that a prediction works. Open `report.pdf`, `results/figures/per_language.png` and `models/advanced.py` in tabs. Close notifications.

---

## 0:00–0:45 · Introduction (face or title slide)

> Hello, I'm [name]. My project is option 3, zero-shot cross-lingual transfer, on natural language inference.
> The question: if I fine-tune a multilingual model on English only, how well does it work in French, Chinese or Swahili, with no training data in those languages?
> I'll cover the task, the models, the experiments, the error analysis, and then a live demo.

## 0:45–2:00 · Task and data (slide: one NLI example per label)

> The task is natural language inference. Given a premise and a hypothesis, the model predicts entailment, neutral or contradiction.
> The data is XNLI. Dev and test sets were human-translated into 15 languages, including low-resource ones like Swahili and Urdu. The test set has 5,010 pairs per language, and the same items appear in every language. That lets me compare languages item by item and run paired statistical tests.
> Training uses English only: a balanced 20,000-pair subsample of MNLI. I select hyperparameters and the best epoch on English dev data only, so the setting is really zero-shot.
> I used a reduced budget: 20,000 pairs and 2 epochs, on a laptop. So my absolute numbers are lower than published ones.

## 2:00–3:30 · Models and code (screen: `models/advanced.py`, then `models/baseline.py`)

> The main model is XLM-R base. For comparison I use multilingual BERT. On top of each encoder I wrote my own head: dropout, a linear layer, tanh, dropout, and a linear layer with three outputs, on the first-token representation.
> [Show the head in the code.] Premise and hypothesis go in as one sequence pair.
> I also built three baselines: the majority class, a logistic regression on word-overlap features, and a hypothesis-only TF-IDF model. The last one matters because it shows how far annotation artifacts alone can go.
> Training is a custom loop: AdamW, warmup and linear decay, gradient clipping. I chose the learning rate with a grid on English dev data: 3e-5 won for both models.
> There are 21 unit tests covering preprocessing, the forward pass, metrics and the statistical tests. [Optional: run `python -m pytest tests` on screen, 2 seconds.]

## 3:30–5:30 · Main results (screen: `per_language.png`, then the T1 table)

> Here is the accuracy per language, averaged over three seeds.
> Majority class gets 33%. The best non-neural baseline gets 42.5% on average, though the hypothesis-only model reaches 59% on English. It collapses elsewhere because its vocabulary doesn't transfer.
> XLM-R reaches 67.2% on average, mBERT 61.6%. That 5.6-point difference is significant: Welch t-test, p = 0.001 over seeds.
> Per language, a paired bootstrap and an exact McNemar test agree that XLM-R is better on 14 of 15 languages. The exception is Chinese. The biggest differences are Thai, 20 points, and Swahili, 10 points.
> The gap to English goes from 4 points for Spanish to 16 for Swahili. Urdu and Hindi are also large.
> I tried to explain the gap with a coarse typological distance and with tokenizer fertility. Neither correlates significantly with the gap, with only 14 languages. So I can't say what drives it. The honest conclusion is that my features are too coarse or the sample is too small.

## 5:30–8:00 · Ablations (screen: tables T5, T6, T7, T4 in the report)

> I ran several ablations.
> **Training size.** From 5,000 to 50,000 English pairs, average non-English accuracy goes from 52% to 70%. The 2,000-pair run barely started learning, so it says nothing about low-resource transfer.
> **Freezing.** Freezing the embedding matrix, two thirds of the parameters, did not hurt: non-English accuracy even went up by 1.1 points. Freezing six more layers costs 1.9 points.
> **Source language.** I trained on machine-translated data in German, Russian, Chinese, Arabic and Swahili. Russian, Arabic and Chinese transfer about as well as English, within seed noise. Two caveats. Chinese training failed to converge twice at my default learning rate, so I report it with a lower one, and say so. And Swahili is weak, probably because of noisy translated training data.
> **Translate-test.** I translated the test sets into English with Marian models and classified them with the English model. It helps for German, Chinese, Arabic and Turkish by about 2 points, does nothing for Russian, and hurts Hindi by 5 points.
> Limits: single seed for the ablations, so small differences should not be over-read.

## 8:00–10:00 · Error analysis (screen: `results/error_analysis.md`, tables)

> I categorized all 24,854 errors of the main model, using the English version of each pair.
> First, a split: an error is *shared* if the model is also wrong in English, and *transfer-induced* if it is right in English. Shared errors are almost constant across languages, around 850. What grows with distance is the transfer-induced part: 38% of errors for Spanish, 58% for Swahili.
> Second, the categories. Negation, quantifiers, numbers, low overlap. But 39% of errors fall in none of my rules, so my categories are only a partial explanation.
> Third, the confusion. The most common error is entailment predicted as neutral. The model is conservative.
> Qualitative examples: [pick two from the report §6.4] a negated hypothesis triggers contradiction even when the sentence is entailed, and in Hindi the model calls two unrelated numbers a contradiction.
> And the category mix of transfer errors is the same for near and far languages, so transfer degrades everything, rather than creating one special error type.

## 10:00–12:00 · Live demo (screen: Streamlit app)

> Now the demo, `streamlit run app.py`.
> 1. Pick an example from the selector, for instance a French pair. Click Predict. Show the label, the probability bars, the confidence, the inference time and the model size.
> 2. Show the highlighted words: this is an occlusion explanation. I remove each word and see how much the prediction changes. It is a rough proxy, not a proof of what the model uses.
> 3. Type your own pair in another language, for example Spanish.
> 4. Show error handling: click Predict with an empty box and show the message.
> 5. Open the batch tab, upload a small CSV, show the table. [Only if you tested the upload before recording.]
> 6. Show the "results across languages" tab.

## 12:00–12:45 · Limitations and conclusion (slide)

> Limitations: reduced scale, one seed in the ablations, coarse typology, machine-translated training data in the source study, rule-based error categories.
> Conclusion: training on English alone gets XLM-R to 67% on 15 languages, significantly better than mBERT. The gap to English comes from errors the model does not make in English. Future work: full-scale training, more seeds, per-language learning rates, richer typological features.
> Thank you. The code, the report and the Docker instructions are in the repository.

---

## Likely questions (prepare answers)

- **Why XLM-R and not mBERT?** I compare both. XLM-R is trained on more data and does better, especially on Thai and Swahili.
- **Why is the test accuracy lower than in the papers?** I use 20k pairs and 2 epochs, not the full 393k pairs.
- **Is selecting on English dev really zero-shot?** Yes, no target-language labels are used for any choice.
- **Why did Chinese training fail?** The loss stayed at chance level at lr 3e-5 for two seeds. Data checks were fine. It trained at 2e-5. I don't know the exact cause.
- **Why did translate-test hurt Hindi?** I did not measure translation quality. A weaker Hindi to English model is my guess.
- **What did you write yourself?** Be ready to walk through the head, the training loop, the evaluation functions and one baseline. If you did not write a part, say how you reviewed it.
- **Docker?** Written, but I was not able to build it on my machine. Say so rather than claiming it works, unless you built it first.
