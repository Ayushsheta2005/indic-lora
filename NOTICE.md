# Third-party material

| What | Where it is used | Licence |
|---|---|---|
| [MASSIVE 1.1](https://github.com/alexa/massive), © Amazon.com, Inc. or its affiliates | Training and test sentences. Downloaded, not stored here; a few sentences are quoted in the README and `results/errors.json` | CC BY 4.0 |
| [SLURP](https://github.com/pswietojanski/slurp) | MASSIVE was made by translating and localising it | CC BY 4.0 |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), © Alibaba Cloud | Base model. The adapter is trained on top of it | Apache-2.0 |
| [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | Sentence vectors for a baseline and for finding similar examples | MIT |
| [Aya dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset), Cohere Labs | Ordinary chat rows mixed into training of the release adapter | Apache-2.0 |
| [Belebele](https://huggingface.co/datasets/facebook/belebele), © Meta | General-ability check. Downloaded, not stored here | CC BY-SA 4.0 |
| [SIB-200](https://huggingface.co/datasets/Davlan/sib200) (FLORES-200 sentences) | General-ability check. Downloaded, not stored here | CC BY-SA 4.0 |
| [PEFT](https://github.com/huggingface/peft), [Transformers](https://github.com/huggingface/transformers) | Libraries | Apache-2.0 |

MASSIVE's own notice says: "MASSIVE was created by translating and localizing the English text data from SLURP into 50 languages."

The code in this repository is under the MIT licence (see `LICENSE`).
