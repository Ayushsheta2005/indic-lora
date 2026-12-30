"""Ordinary chat turns mixed into training, so that learning intents does not wipe out everything else.

Source: Aya dataset (Cohere Labs, Apache-2.0), questions and answers written by people. English, Hindi and Telugu
in equal parts. These rows have no "Classify the intent." line, which teaches the model to switch behaviour on it.
"""
import random
import urllib.request

from . import ROOT

URL = ("https://huggingface.co/datasets/CohereLabs/aya_dataset/resolve/"
       "f9ea04583f02a8f86404ff6c58bf75fe637df8a2/data/train-00000-of-00001.parquet")
MAX_PROMPT, MAX_ANSWER = 128, 64


def encode_chat(tok, question, answer):
    """Only the answer is scored, cut to 64 tokens to keep memory flat."""
    p = tok.encode(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                   add_special_tokens=False)
    a = tok.encode(answer + "<|im_end|>", add_special_tokens=False)[:MAX_ANSWER]
    return {"input_ids": p + a, "labels": [-100] * len(p) + a}


def examples(tok, n, seed):
    import pyarrow.parquet as pq
    path = ROOT / "data" / "raw" / "general" / "aya-train.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    table = pq.read_table(path, columns=["inputs", "targets", "language_code"]).to_pylist()
    out = []
    for lang in ("eng", "hin", "tel"):
        pool = [r for r in table if r["language_code"] == lang]
        random.Random(f"{seed}-{lang}").shuffle(pool)
        kept = 0
        for r in pool:
            if kept == n // 3:
                break
            e = encode_chat(tok, r["inputs"], r["targets"])
            if sum(l == -100 for l in e["labels"]) <= MAX_PROMPT:
                out.append(e)
                kept += 1
    return out
