# indic-lora

**When is fine-tuning a small language model worth it for Hindi and Telugu?** LoRA on Qwen3-0.6B and Qwen3-1.7B for sorting voice-assistant requests into
60 intents, compared with cheap classifiers and good prompts, with a release gate that decides whether an adapter may ship.

- **It did not beat the best cheap classifier.** The rule set before training was: win against every baseline, on the same 8,000 labelled sentences. LoRA scores
  74.6% macro-F1; logistic regression on e5 sentence vectors scores 75.0%.
- **With all 21,616 sentences, model size decides.** On the 0.6B model plain LoRA ties with e5 over three seeds (79.1% against 78.9%). On the 1.7B model it is clearly ahead:
  **82.7% macro-F1 and 85.9% accuracy**, +3.8 points [+2.4, +5.2] over e5. That is one seed.
- **It clearly beats prompting the same model:** at 0.6B with all the data, +10.1 points over the 8 most similar examples in the prompt and +62 over no examples.
- **The release gate refused both 0.6B adapters trained on all the data on the laptop, including the best one.** Plain LoRA pushed English reading comprehension from 46% down to 26%, where 25% is guessing, and the
  intent score showed nothing wrong. The 1.7B adapter has the same damage (54% to 26%). Mixing ordinary chat into training brought English back to 44%, but Hindi stayed low (34% to 22%), so the gate still said no.

![Macro-F1 against the number of training sentences](docs/learning_curve.png)

*Tune split. LoRA without chat rows: three seeds at 500 and 8,000 rows, one elsewhere. Classifiers: three seeds, one with all rows. Bands: 95% bootstrap intervals.*

## Results

Official MASSIVE test set, 2,974 requests per language, both languages together. All figures in this section are **measured**. Raw answers:
[`results/preds/test/`](results/preds/test/), one file per system. Square brackets: 95% interval.

**Same 8,000 training rows, three seeds each. This is the test that was planned.**

| System | Macro-F1 | Accuracy | LoRA is ahead by, macro-F1 |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 71.5 [69.8, 73.5] | 76.7 | +3.1 [+1.5, +4.7] |
| e5 vectors + logistic regression | **75.0** [73.1, 77.3] | 78.9 | −0.4 [−1.8, +1.0] |
| LoRA on Qwen3-0.6B | 74.6 [72.7, 76.8] | 78.7 | |

**All 21,616 rows, and prompting.** The last column compares with the best 0.6B adapter, "LoRA + chat rows". Plain LoRA has three seeds, the two bold rows one each.

| System | Macro-F1 | Accuracy | LoRA + chat rows is ahead by, macro-F1 |
|---|---:|---:|---:|
| Always the most common label | 0.2 | 7.0 | |
| Qwen3-0.6B, no examples | 18.9 [17.7, 20.0] | 23.7 | +61.7 [+59.7, +63.9] |
| Qwen3-0.6B, 8 fixed examples | 20.0 [18.8, 21.2] | 22.9 | +60.6 [+58.5, +62.8] |
| Qwen3-0.6B, 8 most similar examples | 70.6 [68.5, 72.9] | 74.2 | +10.1 [+8.3, +11.8] |
| TF-IDF + logistic regression | 78.0 [76.0, 80.0] | 81.3 | +2.6 [+1.0, +4.4] |
| e5 vectors + logistic regression | 78.9 [76.8, 81.4] | 81.5 | +1.7 [+0.2, +3.0] |
| LoRA on Qwen3-0.6B, three seeds | 79.1 [77.2, 81.3] | 82.9 | +1.5 [+0.4, +2.7] |
| **LoRA on Qwen3-0.6B + 3,000 chat rows** | **80.6** [78.6, 82.8] | **83.3** | |
| **LoRA on Qwen3-1.7B** | **82.7** [80.7, 85.3] | **85.9** | −2.1 [−3.5, −0.9] |

Read the small gaps with care. The intervals cover the choice of test sentences, not the luck of one training run, and plain LoRA
on the 0.6B model only tied with e5 (+0.1 [−1.3, +1.5]). Its three seeds scored 79.6, 79.4 and 78.2; a fourth run on the laptop scored 79.1.
The accuracy lead of LoRA + chat rows over e5 is +1.7 points [+0.7, +2.7].

The 1.7B model beats everything else here: +3.8 [+2.4, +5.2] over e5, +4.7 [+3.2, +6.7] over TF-IDF and +3.6 [+2.6, +4.8] over the 0.6B model with the same training.
It was not compared with prompting the 1.7B model itself.

Accuracy in Hindi and Telugu: 84.2% / 82.3% for LoRA + chat rows, 86.9% / 84.9% for the 1.7B model. Published accuracy on the same test set, for encoders trained on all rows without removing overlaps:
XLM-R 85.8% / 84.5% ([MASSIVE paper](https://arxiv.org/abs/2204.08582)). So the 0.6B model stays behind a good encoder, and the 1.7B model is about level with it.

### How much data does it need?

Macro-F1 on the tune split ([`results/tables.md`](results/tables.md)):

| Training rows | TF-IDF | e5 | LoRA |
|---:|---:|---:|---:|
| 500 | 34.1 | 45.9 | **52.4** |
| 2,000 | 56.5 | 64.4 | 64.6 |
| 8,000 | 73.2 | 73.8 | 75.1 |
| 21,616 | 80.5 | 78.1 | 79.9 |

The lead at 500 rows was checked on test with three seeds each. It holds for macro-F1 but **not** for accuracy: LoRA is much better on the
20 rarest intents (average F1 38 against 25) and level on the rest.

| 500 training rows, test | Macro-F1 | Accuracy |
|---|---:|---:|
| TF-IDF + logistic regression | 34.8 [33.8, 35.9] | 46.5 |
| e5 vectors + logistic regression | 47.8 [46.5, 49.4] | **61.9** |
| LoRA on Qwen3-0.6B | **52.2** [50.8, 54.0] | 59.8 |
| LoRA minus e5 | +4.5 [+3.2, +5.7] | −2.1 [−3.2, −1.0] |

### Did it damage the model?

Reading comprehension (Belebele, 200 questions per language, guessing gives 25%) and loss per token on ordinary sentences, with the adapter switched on
([`results/general/`](results/general/)):

| | English | Hindi | Telugu | Hindi text loss | Telugu text loss |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B, untouched | 46.0 | 34.0 | 29.0 | 1.71 | 1.32 |
| LoRA, all rows (laptop seed) | 26.5 | 22.0 | 25.0 | 8.21 | 8.47 |
| LoRA, all rows (average of three GPU seeds) | 27.2 | 23.8 | 24.7 | 9.84 | 10.02 |
| LoRA, all rows + 3,000 chat rows | 44.0 | 22.5 | 26.5 | 2.13 | 1.43 |
| Pilot: LoRA, 2,000 rows + 300 chat rows | 57.5 | 37.0 | 30.0 | 1.95 | 1.47 |
| Qwen3-1.7B, untouched | 54.0 | 32.5 | 28.0 | 1.42 | 1.04 |
| LoRA on Qwen3-1.7B, all rows | 26.5 | 26.0 | 26.5 | 7.37 | 7.53 |

Plain LoRA: yes, badly, and the larger model is no safer: the adapter with the best intent score also reads at guessing level. The chat rows are question-answer pairs from the Aya dataset. They repaired most of the damage to Hindi and Telugu text and to English reading, but not
Hindi reading, and English text loss stayed high (5.05 against 4.04). The pilot had looked like a full fix. Ten times more training probably undid part of it.

The gate allows a fall of 5 points on average over the three languages. LoRA + chat rows fell 5.3, so it is **refused**. That is close to the line, and 200 questions per
language cannot settle it (95% interval: −11.8 to +1.3), but the limit was fixed before training and stays. More chat rows, or fewer steps, are the next thing to try.

### Where it was run

The three all-rows seeds and the 1.7B model were trained on a free Kaggle machine (Tesla T4, 32-bit floats) with [`notebooks/train_gpu.ipynb`](notebooks/train_gpu.ipynb): about 70 minutes
per seed and 3 hours 10 minutes for the 1.7B model. Everything else was trained on an Apple M5 laptop, and all test answers were produced there. As a check, one adapter was scored on both
machines: 1,966 of 1,977 answers were the same.

A first GPU run in 16-bit floats failed: two of three seeds turned into NaN halfway through training. The code now uses 32-bit floats on GPUs without bfloat16 and stops at the first NaN.
See change 9 in [`PLAN.md`](PLAN.md).

## Where it fails

For LoRA with all rows, no chat rows: 1,010 of 5,948 test answers are wrong ([`results/errors.json`](results/errors.json)).

- **`general_quirky` is a catch-all.** "आलू पराठा क्या है" (what is aloo paratha) is labelled small talk, and the model says definition. The most common mix-up is `general_quirky` with
  `qa_factoid`: 46 errors.
- **Some labels are doubtful.** Where the dataset's own reviewers all agreed with the label, the error rate is 13%. Where most of them rejected it, 47%.
- **Sometimes the model looks right.** "मेरे कैलेंडर से मेरे कार की पेमेंट हटा दो" (remove my car payment from my calendar) is labelled `lists_remove`; the model says `calendar_remove`.
  "లైట్లు ఆఫ్ చేయండి" (switch the lights off) is labelled `iot_hue_lightdim`; the model says `iot_hue_lightoff`.
- **Real mistakes.** "शतरंज लॉन्च करें" (launch chess) becomes `calendar_set`. "क्या ये शुक्रवार है" (is it Friday) becomes `datetime_query` with 93% confidence.
- **Confidence is useful.** Answering only when confidence is at least 0.8 covers 80% of requests at 93% accuracy. The rest could go to a question back to the user.

## How it was done

- **Data.** [MASSIVE 1.1](https://github.com/alexa/massive). 133 Hindi and 87 Telugu test sentences also appear in the original training set. Those rows, near-duplicates and
  second translations of the same English sentence were removed from training. Test was left whole.
- **Fair baselines.** Every prompt can only answer with a valid label. Three prompts were tried, each with and without
  [calibration](https://arxiv.org/abs/2102.09690). Classifiers and LoRA were tuned on the same split.
- **Intervals.** Hindi and Telugu rows are translations of each other, so the bootstrap resamples sentences and takes both languages together.
- **LoRA.** Rank 16, alpha 32, all seven projections, learning rate 5e-4, 3 epochs. 10.1M trained weights, 1.7% of the model.
- **Release gate.** Better macro-F1 beyond doubt, no loss in either language, no label collapsing, general ability kept. The rule was written before training. It accepts and refuses
  correctly in [`tests/test_gate.py`](tests/test_gate.py), and it refused a deliberately bad adapter trained on random labels. Every decision:
  [`results/gate/`](results/gate/).

The plan, its review and every later change with its reason: [`PLAN.md`](PLAN.md).

## Run it

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 && uv pip install -e '.[dev]'
```

```bash
.venv/bin/python -m indiclora.data
```

```bash
.venv/bin/python -m pytest -q
```

Rebuild all tables from the stored answers, no GPU needed:

```bash
.venv/bin/python -m indiclora.report
```

Ask the gate:

```bash
.venv/bin/python -m indiclora.gate --candidate lora:release --incumbent few-nearest
```

Train a small adapter (about 5 minutes on an M5, 7 GB of GPU memory) and try it:

```bash
.venv/bin/python -m indiclora.train --name small --n 2000 --rank 16 --lr 5e-4 --targets all --replay 300 --micro-batch 4
```

```bash
.venv/bin/python -m indiclora.export --run small
```

```bash
.venv/bin/python -m indiclora.demo "कल सुबह सात बजे मुझे जगा देना" "లైట్ ఆఫ్ చేయి"
```

The whole study: `scripts/study.py`, stages `tune`, `choose`, `curve`, `pilot`, `full`, `final`. To share an adapter: `python -m indiclora.export --run small --upload NAME/REPO`.

## Limits

- Clean text, one short request at a time. No speech-recognition errors, no Hindi in Latin letters.
- The 1.7B and chat-row results are one seed each. No adapter passed the release gate. The GPU ones were not put to it, but would fail: reading fell by 10 to 12 points and the limit is 5.
- Qwen may have seen MASSIVE during pretraining. That can't be checked. Its low score without examples suggests it did not learn the labels.
- Some labels have only a few test rows (one has 2), so macro-F1 is noisy. That is why accuracy stands next to it.

Licences of the model and the data: [`NOTICE.md`](NOTICE.md). Code: MIT.
