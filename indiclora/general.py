"""Did fine-tuning on intents damage the model's general ability?

Two checks, for the base model and for the model with the adapter switched on:
  * Belebele: reading comprehension with four choices, in English, Hindi and Telugu (chance is 25%).
  * Text loss: average loss per token on ordinary FLORES sentences (from SIB-200).
Both datasets are CC BY-SA 4.0. They are downloaded, not stored in this repo.
"""
import csv
import json
import urllib.request

import torch

from . import ROOT

BELEBELE = "https://huggingface.co/datasets/facebook/belebele/resolve/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/{}.jsonl"
SIB200 = "https://huggingface.co/datasets/Davlan/sib200/resolve/38977a667f6fc264d5c26ec57a01e16db040b358/data/{}/test.tsv"
FLORES = {"en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu"}
PER_LANG = 200


def base_file(run=""):
    """Stored answers of the untouched model that a run started from."""
    big = "1.7b" in run.lower()
    return ROOT / "results" / "general" / ("base-1.7b.json" if big else "base.json")


def _fetch(url, name):
    path = ROOT / "data" / "raw" / "general" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def questions(lang):
    rows = [json.loads(line) for line in _fetch(BELEBELE.format(FLORES[lang]), f"belebele-{lang}.jsonl").open()]
    rows.sort(key=lambda r: (r["link"], r["question_number"]))      # the same questions in every language
    return rows[::len(rows) // PER_LANG][:PER_LANG]


def sentences(lang):
    with _fetch(SIB200.format(FLORES[lang]), f"sib200-{lang}.tsv").open() as f:
        return [r["text"] for r in csv.DictReader(f, delimiter="\t")]


def _batches(items, size):
    order = sorted(range(len(items)), key=lambda i: len(items[i]))
    for s in range(0, len(order), size):
        yield order[s:s + size]


@torch.inference_mode()
def belebele(model, tok, lang, batch_size=16):
    """1 or 0 for every question."""
    letters = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
    rows = questions(lang)
    prompts = [("<|im_start|>user\nRead the passage and answer the question with A, B, C or D.\n\n"
                f"{r['flores_passage']}\n\nQuestion: {r['question']}\n"
                + "\n".join(f"{c}. {r[f'mc_answer{i}']}" for i, c in enumerate("ABCD", 1))
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") for r in rows]
    right = [0] * len(rows)
    for idx in _batches(prompts, batch_size):
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, pad_to_multiple_of=64,
                  add_special_tokens=False).to(model.device)
        best = model(**enc, logits_to_keep=1).logits[:, -1, letters].argmax(-1).tolist()
        for i, b in zip(idx, best):
            right[i] = int(str(b + 1) == str(rows[i]["correct_answer_num"]))
    return right


@torch.inference_mode()
def text_loss(model, tok, lang, batch_size=8):
    """Average loss per token on ordinary sentences. Lower is better."""
    texts, total, count = sentences(lang), 0.0, 0
    for idx in _batches(texts, batch_size):
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, padding_side="right",
                  add_special_tokens=False).to(model.device)
        target = enc.input_ids[:, 1:].masked_fill(enc.attention_mask[:, 1:] == 0, -100)
        logits = model(**enc).logits[:, :-1].float()
        total += float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                                         ignore_index=-100, reduction="sum"))
        count += int((target != -100).sum())
    return total / count


def check(model, tok, batch_size=16):
    return {"belebele": {l: belebele(model, tok, l, batch_size) for l in FLORES},
            "text_loss": {l: round(text_loss(model, tok, l, max(1, batch_size // 2)), 4) for l in FLORES}}


def main():
    import argparse

    from . import BASE_MODEL
    from .model import load_model, load_tokenizer
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="run name; leave out for the base model")
    p.add_argument("--adapter", help="adapter folder, if it is not runs/<name>/adapter")
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    adapter = a.adapter or (ROOT / "runs" / a.run / "adapter" if a.run else None)
    out = ROOT / "results" / "general" / (f"lora_{a.run}.json" if a.run else base_file(BASE_MODEL).name)
    if out.exists():
        print(out.stem, "already done")
        return
    result = check(load_model(adapter), load_tokenizer(), a.batch_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result) + "\n")
    print(out.stem, {l: sum(v) / len(v) for l, v in result["belebele"].items()}, result["text_loss"])


if __name__ == "__main__":
    main()
