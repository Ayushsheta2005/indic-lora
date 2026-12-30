---
base_model: Qwen/Qwen3-0.6B
library_name: peft
license: apache-2.0
language: [hi, te]
datasets: [AmazonScience/massive, CohereLabs/aya_dataset]
pipeline_tag: text-classification
tags: [lora, intent-classification, hindi, telugu]
---

# Hindi and Telugu intent classifier (LoRA on Qwen3-0.6B)

Reads one request to a voice assistant in Hindi or Telugu (English words mixed in are fine) and answers with one of 60 intents,
such as `alarm_set` or `iot_hue_lightoff`.

- **Base model:** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0), revision `c1899de289a04d12100db370d81485cdf75e47ca`
- **Training data:** 21,616 Hindi and Telugu requests from [MASSIVE 1.1](https://github.com/alexa/massive) (Amazon, CC BY 4.0,
  built on SLURP, CC BY 4.0), with every sentence that also appears in dev or test removed. Fingerprint `362c8a04da142964`
- **Chat rows mixed in:** 3,000 question-answer pairs from the [Aya dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Cohere Labs, Apache-2.0), to protect general ability
- **Method:** LoRA rank 16, alpha 32, 3 epochs, learning rate 0.0005, seed 0. 10.1M trained weights

## Measured on the official MASSIVE test set (2,974 requests per language)

| | Macro-F1 | Accuracy |
|---|---|---|
| Both | 80.6 [78.6, 82.8] | 83.3 [82.1, 84.4] |
| Hindi | 80.5 [78.1, 83.3] | 84.2 [82.9, 85.5] |
| Telugu | 80.6 [78.4, 82.8] | 82.3 [81.0, 83.7] |

Square brackets: 95% bootstrap interval.

## Use

The prompt and the list of allowed labels are part of the model. Use the project's own loader:

```python
from indiclora.demo import IntentClassifier
classify = IntentClassifier("path/to/this/folder")
print(classify(["कल सुबह सात बजे मुझे जगा देना"]))
```

## Limits

- Short, single requests to a voice assistant. Not tested on speech-recognition errors, Hindi in Latin letters, or other topics.
- It always picks one of the 60 labels, even for text that fits none. Use the confidence to ask again.
- Made for this one task. With it switched on, reading comprehension (Belebele, 200 questions each in English/Hindi/Telugu, 25% is guessing) is 44/22/26% against 46/34/29% for the base model.
- The project's own release gate refused it. Failed checks: over e5 (macro-F1 is better, general ability kept); over few-nearest (general ability kept); over tfidf (macro-F1 is better, no loss in te, general ability kept).
