"""Put a trained adapter, its labels and a model card in one folder, ready to share.

    python -m indiclora.export --run main-s0
    python -m indiclora.export --run main-s0 --upload YOUR_NAME/qwen3-0.6b-indic-intent

The second form needs `hf auth login` first and creates a private repo. Nothing is uploaded without --upload.
"""
import argparse
import json
import shutil

from . import BASE_MODEL, BASE_REVISION, ROOT, data
from .demo import ADAPTER
from .metrics import Bootstrap
from .predict import answers, path_for

CARD = """---
base_model: {base}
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

- **Base model:** [{base}](https://huggingface.co/{base}) (Apache-2.0), revision `{rev}`
- **Training data:** {n:,} Hindi and Telugu requests from [MASSIVE 1.1](https://github.com/alexa/massive) (Amazon, CC BY 4.0,
  built on SLURP, CC BY 4.0), with every sentence that also appears in dev or test removed. Fingerprint `{hash}`{replay}
- **Method:** LoRA rank {rank}, alpha {alpha}, {epochs:g} epochs, learning rate {lr}, seed {seed}. {params:.1f}M trained weights

## Measured on the official MASSIVE test set (2,974 requests per language)

| | Macro-F1 | Accuracy |
|---|---|---|
{results}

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
- Made for this one task. {general}
"""


def general_line(run):
    from .general import base_file
    folder = ROOT / "results" / "general"
    if not (folder / f"lora_{run}.json").exists():
        return "Effect on other text not measured."
    base, new = (json.loads(f.read_text())["belebele"] for f in (base_file(run), folder / f"lora_{run}.json"))
    pct = lambda d: "/".join(f"{100 * sum(d[l]) / len(d[l]):.0f}" for l in ("en", "hi", "te"))
    return (f"With it switched on, reading comprehension (Belebele, 200 questions each in English/Hindi/Telugu, 25% is guessing) "
            f"is {pct(new)}% against {pct(base)}% for the base model.")


def gate_line(run):
    """What the release gate said, when it was asked."""
    said = [json.loads(f.read_text()) for f in sorted((ROOT / "results" / "gate").glob(f"lora_{run}_over_*.json"))]
    no = [f"over {d['incumbent']} ({', '.join(c['check'] for c in d['checks'] if not c['passed'])})" for d in said if not d["accepted"]]
    return f"\n- The project's own release gate refused it. Failed checks: {'; '.join(no)}." if no else ""


def card(run):
    info = json.loads((ROOT / "runs" / run / "run.json").read_text())
    system, lines = f"lora:{run}", []
    if path_for(system, "test").exists():
        rows = data.load("test")
        pred = answers(system, "test", rows)
        for name, langs in (("Both", ("hi", "te")), ("Hindi", ("hi",)), ("Telugu", ("te",))):
            at = [i for i, r in enumerate(rows) if r["lang"] in langs]
            b = Bootstrap([rows[i]["id"] for i in at], [rows[i]["intent"] for i in at], data.labels())
            cell = [b.ci([pred[i] for i in at], m) for m in ("macro_f1", "accuracy")]
            lines.append(f"| {name} | " + " | ".join(
                f"{100 * c['point']:.1f} [{100 * c['lo']:.1f}, {100 * c['hi']:.1f}]" for c in cell) + " |")
    return CARD.format(base=BASE_MODEL, rev=BASE_REVISION, n=info["n"], hash=info["data_hash"], replay=(
                           f"\n- **Chat rows mixed in:** {info['replay']:,} question-answer pairs from the "
                           "[Aya dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Cohere Labs, Apache-2.0), "
                           "to protect general ability" if info.get("replay") else ""), general=general_line(run) + gate_line(run),
                       rank=info["rank"],
                       alpha=info["alpha"], epochs=info["epochs"], lr=info["lr"], seed=info["seed"],
                       params=info["trainable_params"] / 1e6, results="\n".join(lines) or "| not run yet | | |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--upload", metavar="NAME/REPO")
    a = p.parse_args()
    ADAPTER.mkdir(parents=True, exist_ok=True)
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy(ROOT / "runs" / a.run / "adapter" / f, ADAPTER / f)
    (ADAPTER / "labels.json").write_text(json.dumps(data.labels(), indent=1) + "\n")
    (ADAPTER / "README.md").write_text(card(a.run))
    print("wrote", ADAPTER)
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.upload, private=True, exist_ok=True)
        print(api.upload_folder(repo_id=a.upload, folder_path=ADAPTER))


if __name__ == "__main__":
    main()
