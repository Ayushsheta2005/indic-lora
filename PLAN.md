# Plan

Written before any model was trained. Changes made later are listed at the end, with the reason.

## Question

A voice-assistant team has some labelled Hindi and Telugu requests. **Is LoRA on a small open LLM worth it, compared with
a cheap classifier or a good prompt, and how much labelled data does it need?**

## Task and data

| Option | Languages we need | Licence | Size | Verdict |
|---|---|---|---|---|
| **MASSIVE 1.1**, intent | Hindi and Telugu | CC BY 4.0 | 11,514 train + 2,974 test per language, 60 labels | **Chosen.** Human translations with reviewer votes, published baselines on the same test set |
| MTOP, intent | Hindi only | mirror says "unknown" | 11,330 train, 113 labels | One language, unclear licence |
| SIB-200, topic | Hindi, Telugu, Gujarati | CC BY-SA 4.0 | 701 train, 7 labels | Too small for a learning curve |
| IndicGLUE BBC, topic | Hindi only | "other" | 3,467 train, 14 labels | Labels overlap ("india", "news"), some with 5 rows |

Hindi and Telugu differ in family and script, and Telugu costs Qwen's tokeniser far more: 10.0 tokens per word against 4.3.

Published accuracy on this test set, all training data ([MASSIVE paper](https://arxiv.org/abs/2204.08582), table of intent accuracy):
XLM-R 85.8 Hindi / 84.5 Telugu, mT5 encoder 86.2 / 85.5. So there is a known ceiling to compare with.

## Splits

| Split | Use |
|---|---|
| train | Training only |
| tune | Half of the official dev set, cut by sentence id. Prompt, regularisation, rank |
| gate | The other half. Release decisions only |
| test | Official test set, kept whole. **Used once**, after every choice is written to `results/choices.json` |

## Systems

1. Majority label.
2. TF-IDF of character n-grams + logistic regression.
3. multilingual-e5-small sentence vectors (frozen) + logistic regression. The baseline a sensible engineer would ship.
4. Qwen3-0.6B, zero-shot: best of three prompts on tune.
5. Qwen3-0.6B, 8 fixed examples in the prompt.
6. Qwen3-0.6B, the 8 most similar training examples in the prompt. The strongest prompting baseline.
7. Qwen3-0.6B + LoRA.

## Metric and decision rule

**Macro-F1** over the labels present in the test set, both languages pooled. Also accuracy (to compare with the paper), per
language and per label. 95% intervals from 10,000 bootstrap resamples; differences are paired.

- **Success:** the average of three LoRA seeds beats **every** baseline, with the lower bound of each paired difference above 0.
  All must pass, so no correction for multiple tests is needed. The classical baselines get the same 8,000 rows and the same three
  seeds. They are also reported with **all** 21,616 rows, which is a harder test for LoRA and not part of the rule.
- **Release gate** for one adapter against the system in use, on the gate split. All must hold:
  1. lower bound of the macro-F1 gain above 0;
  2. in each language, lower bound of the accuracy change above −2 points;
  3. no label with 30 or more rows loses more than 0.20 F1;
  4. reading comprehension (Belebele, English + Hindi + Telugu) falls at most 5 points below the base model.

## LoRA study

Fixed: query and value projections (as in the LoRA paper), alpha = 2 × rank, learning rate 2e-4, cosine, 3 epochs, batch 16.
No sweep of these.

- Main setting: 8,000 rows, rank 16.
- Learning curve: 500, 2,000 and 8,000 rows at rank 16.
- Rank: 4, 16 and 64 at 2,000 rows.
- Seeds: three at the main setting (a seed changes the initial weights, the row order and which rows are drawn).
- The full 21,616 rows go in the GPU notebook.

## Review of the first draft

| Problem found | Change |
|---|---|
| **Train and test share sentences.** 133 Hindi and 87 Telugu test rows also appear in train | Drop leaking rows from train, not from test, so numbers stay comparable |
| Two ids can come from one English sentence, so train can hold another translation of a test sentence | Also match on the English source |
| Same command with one word changed | Drop rows with character n-gram similarity of 0.90 or more |
| **Hindi and Telugu rows are translations, so not independent.** Resampling rows makes intervals too narrow | Resample sentence ids, and take both translations together |
| The untuned model would lose marks for format, not understanding | Every system decodes over the same list of valid labels |
| One lazy prompt makes a weak baseline | Three prompts on tune, plus retrieved examples |
| Beating only TF-IDF and zero-shot proves little | Added e5 + logistic regression, and published numbers |
| Accuracy hides rare labels | Macro-F1, per-label table, and gate rule 3 |
| Macro-F1 is noisy: some labels have 1 to 6 test rows per language | Intervals always shown, accuracy next to it |
| Reusing test for release decisions wears it out | Separate gate split |
| Qwen may have seen MASSIVE in pretraining. Can't be ruled out | Zero-shot shows how much it already knows. Stated as a limit |

## Compute budget

One Apple M5 with 16 GB, shared with other work: at most 8 GB and about two hours of GPU time.

Measured before the study, bfloat16 on the GPU, 64 tokens per row:

| Trained projections | Rows at once | Time per token | GPU memory |
|---|---:|---:|---:|
| all seven | 8 | 1.34 ms | 4.0 GB |
| all seven | 4 | 1.71 ms | 3.2 GB |
| **query, value** | **8** | **0.82 ms** | **3.4 GB** |

A row is about 75 tokens, so 8,000 rows × 3 epochs should take about 26 minutes. All seven runs: about 105 minutes, plus prediction.
The first attempt (all seven, longer prompt, dropout, 16 rows at once) needed 16 GB and pushed the machine into swap.

## Changes after the plan was fixed

All made on the tune split, before test was touched.

1. **Calibrated prompts added.** Zero-shot scored only 12 to 14% macro-F1 because the model repeats a few favourite labels. Checked for a
   bug: free generation gives the same answers as the constrained decoder, and the same sentences in English reach 32% accuracy. To keep the
   baseline fair, each prompt also runs with contextual calibration, which subtracts the model's preference on an empty message.
2. **C = 1000 added** to the regularisation grid, because TF-IDF's best value was at the edge.
3. **500 rows train for 12 epochs, not 3.** Three epochs were only 96 steps and the model was plainly underfitted (30% macro-F1). Now it gets
   the same 375 steps as the 2,000-row run. The classical models also train until they converge.
4. **Loss bug fixed** before the runs that count: with two micro-batches per step the gradient was twice as large as intended.
5. **Small LoRA sweep added.** With 2,000 rows and the untuned setting, LoRA reached 52% macro-F1 against 57% for TF-IDF, and rank 64 did
   better than 16, which did better than 4: the correction was too small, not too big. The classical models had been given four settings to choose
   from and LoRA none. LoRA now gets six on the same split: rank 4, 16, 64, learning rate 5e-4 and 1e-3, and all seven projections. The best one
   becomes the main setting.
6. **One LoRA run on all 21,616 rows** (`full-s0`, main setting, seed 0) runs on the laptop as well, about 50 minutes. On tune, TF-IDF with all rows
   (80%) is ahead of LoRA with 8,000 (75%), so the equal-data comparison alone would leave the main question open. It is scored on test once, next to
   the all-rows baselines. The success rule stays the 8,000-row comparison with three seeds. The notebook adds the missing seeds.
   Written before any system was scored on test.
7. **Chat rows mixed in (`--replay`).** The general-ability check failed badly: with the adapter on, English reading fell from 46% to about 25%, which is
   guessing. Gate rule 4 refuses such an adapter, as it should. The standard repair is to mix some ordinary chat into training (Aya dataset, Apache-2.0).
   Tried first with 2,000 rows on tune. If reading stays within the 5 points and tune does not suffer, one adapter is trained on all rows this way and
   put through the unchanged gate. It is scored on test once. The three-seed comparison above is not touched.
   *Pilot result (tune):* with 300 chat rows next to 2,000 intent rows, reading was 57/37/30% in English/Hindi/Telugu against 46/34/29% for the base model.
   Macro-F1 went from 64.6 to 62.3, one seed each. Same ratio for the full run: 3,000 chat rows.
   *Full result:* reading 44/22/26%, 5.3 points below the base model on average, so the gate refused it. The limit was not changed. Test: 80.6 macro-F1.
8. **The low-data claim gets its own check.** On tune, LoRA's clearest lead is at 500 rows (52% against 46% for e5). That was one seed, found while looking at
   tune, so it is only a hypothesis. Two more seeds at 500 rows are trained, and LoRA, e5 and TF-IDF with 500 rows are scored on test once. Written before
   any 500-row system was scored on test. *Result:* confirmed for macro-F1 (+4.5 over e5), not for accuracy (−2.1).
9. **GPU runs: 32-bit floats and two repeated seeds.** The first Colab run (31 Dec 2026) used 16-bit floats, because the T4 has no bfloat16. Seeds 0 and 2 turned into NaN at steps
   2,020 and 800 and scored near zero; seed 1 trained normally and scored 78.8 macro-F1 and 82.8 accuracy on test. Training now uses 32-bit floats on such GPUs and stops at the first
   NaN. Colab then shut the machine down before the repeated seeds were scored, and all files of that run were lost. So all three seeds are trained again in 32 bits, and only those
   will be reported. Written after seed 1's score was seen, before any 32-bit run was scored.
   *Second GPU run (Kaggle, 32 bits):* no NaN, every run reached its last step. Scoring test on the T4 ran out of memory at 128 messages per batch, because one message has 596 tokens. The
   saved adapters were scored on the laptop instead, once. Test: 79.1 macro-F1 and 82.9 accuracy over three seeds, and 82.7 / 85.9 for Qwen3-1.7B. A repeat of the notebook was started by
   accident while its scoring was being fixed; its scores are not used, which was decided before any of the test scores above were seen.
10. **Reading check for the 1.7B model.** Added after its test score was seen. It is compared with the untouched 1.7B model, not with the 0.6B one. *Result:* the same damage. English reading fell
    from 54% to 26.5%, on average 11.8 points over the three languages. The gate would refuse it.
