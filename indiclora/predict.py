"""Run one system over one split and store its answers in results/preds/<split>/<system>.json.

    python -m indiclora.predict --system zero-indic --split tune
    python -m indiclora.predict --system lora:main-s0 --split tune

Systems: majority, tfidf, e5, zero-<prompt>, few-fixed, few-nearest, lora:<run name>.
Add "+cal" to a prompting system to remove the model's own preference for some labels (see label_prior).
Every table is computed from these stored answers, so results can be re-checked without a GPU.
"""
import argparse
import json
import os
import time

from . import ROOT, data
from .metrics import scores

PREDS = ROOT / "results" / "preds"
SHOTS = 8
EMPTY = ("N/A", "[MASK]", "")   # messages without content


def key(r):
    return f"{r['lang']}-{r['id']}"


def path_for(system, split):
    return PREDS / split / (system.replace(":", "_") + ".json")


def save(system, split, rows, pred, conf=None, **info):
    out = {"system": system, "split": split, "data_hash": data.data_hash(rows), **info,
           "labels": {key(r): p for r, p in zip(rows, pred)}}
    if conf:
        out["confidence"] = {key(r): round(c, 4) for r, c in zip(rows, conf)}
    path = path_for(system, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=0) + "\n")
    s = scores([r["intent"] for r in rows], pred, data.labels())
    print(f"{split} {system}: macro-F1 {s['macro_f1']:.4f} accuracy {s['accuracy']:.4f} (n={s['n']})", flush=True)
    return s


def answers(system, split, rows):
    """Stored predictions, in the order of `rows`."""
    d = json.loads(path_for(system, split).read_text())
    if d["data_hash"] != data.data_hash(rows):
        raise SystemExit(f"{system} was run on different data than {split} holds now")
    return [d["labels"][key(r)] for r in rows]


def limit(rows, n):
    """First n rows per language in a fixed shuffled order. Used to try prompts cheaply."""
    return rows if not n else data.subset(rows, 2 * n, seed=0)


def classical(system, train, rows, C):
    from . import baselines
    if system == "majority":
        return baselines.majority(train, rows)
    return (baselines.tfidf if system == "tfidf" else baselines.e5_logreg)(train, rows, C)


def language_model(system, rows, batch_size, adapter=None):
    """Returns (labels, confidences, seconds spent classifying)."""
    from .model import LabelTrie, classify, label_prior, load_model, load_tokenizer
    from .prompts import SYSTEM, chat, system_with_labels
    names = data.labels()
    system, calibrate = system.removesuffix("+cal"), system.endswith("+cal")
    tok = load_tokenizer()
    trie = LabelTrie(tok, names)
    shots = [[] for _ in rows]
    if system.startswith("lora:"):
        adapter, sys_prompt = adapter or ROOT / "runs" / system[5:] / "adapter", SYSTEM
    else:
        variant = system[5:] if system.startswith("zero-") else best_prompt().removesuffix("+cal")
        sys_prompt = system_with_labels(variant, names)
    if system.startswith("few-"):
        train = data.load("train")
        if system == "few-fixed":
            # eight different intents, four examples per language, the same for every question
            pick, seen = [], set()
            for r in data.subset(train, 400, seed=0):
                if r["intent"] not in seen and sum(p["lang"] == r["lang"] for p in pick) < SHOTS // 2:
                    pick.append(r)
                    seen.add(r["intent"])
            shots = [pick] * len(rows)
        else:
            from . import baselines
            near = baselines.nearest(baselines.embed(train), baselines.embed(rows), SHOTS)
            shots = [[train[j] for j in js] for js in near]
    model = load_model(adapter)
    # the chat turns that all prompts share (instructions, fixed examples) are run once
    prompts = [chat(sys_prompt, s, r["text"]) for s, r in zip(shots, rows)]
    shared = os.path.commonprefix(prompts)
    prefix = shared[:shared.rfind("<|im_start|>")]
    prompts = [p[len(prefix):] for p in prompts]
    start = time.time()
    if calibrate and system == "few-nearest":
        raise SystemExit("few-nearest has a different prompt for every message, so there is no single prior")
    prior = label_prior(model, tok, trie, [chat(sys_prompt, shots[0], t) for t in EMPTY]) if calibrate else None
    pred, conf = classify(model, tok, trie, prompts, batch_size, prefix, prior)
    return pred, conf, time.time() - start


def best_prompt():
    f = ROOT / "results" / "choices.json"
    return json.loads(f.read_text())["prompt"]


def run(system, split, C=None, n=0, train_rows=0, seed=0, batch_size=32, tag="", adapter=None):
    name = system + (f"-{tag}" if tag else "")
    if path_for(name, split).exists():
        print(f"{split} {name}: already done")
        return
    if split == "test" and not (ROOT / "results" / "choices.json").exists():
        raise SystemExit("Fix all choices on tune first (results/choices.json). Test is used once.")
    rows = limit(data.load(split), n)
    if system in ("majority", "tfidf", "e5"):
        train = data.load("train")
        train = data.subset(train, train_rows, seed) if train_rows else train
        start = time.time()
        pred = classical(system, train, rows, C)
        save(name, split, rows, pred, C=C, train_rows=len(train), seed=seed, seconds=round(time.time() - start, 1))
    else:
        pred, conf, sec = language_model(system, rows, batch_size, adapter)
        save(name, split, rows, pred, conf, seconds=round(sec, 1), rows_per_second=round(len(rows) / sec, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True)
    p.add_argument("--split", choices=["tune", "gate", "test"], required=True)
    p.add_argument("--C", type=float, default=10, help="inverse regularisation for the classical models")
    p.add_argument("--n", type=int, default=0, help="only this many rows per language")
    p.add_argument("--train-rows", type=int, default=0, help="training rows for the classical models, 0 = all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--tag", default="")
    p.add_argument("--adapter", help="adapter folder, if it is not runs/<name>/adapter")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
