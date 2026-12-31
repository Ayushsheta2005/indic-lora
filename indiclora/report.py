"""Turn stored answers into tables: results/summary.json and results/tables.md.

    python -m indiclora.report

Needs no GPU: it reads results/preds/ and results/runs/ and computes everything from them.
"""
import json
from pathlib import Path

import numpy as np

from . import LANG_NAMES, ROOT, data
from .metrics import Bootstrap, scores
from .predict import PREDS, answers

SEEDS = (0, 1, 2)
MAIN = [f"lora:main-s{s}" for s in SEEDS]
LOW = [f"lora:n500-s{s}" for s in SEEDS]
CHAT = ["lora:release"]
FULL = [f"lora:full-s{s}" for s in SEEDS]
GPU = [f"lora:gpu-s{s}" for s in SEEDS]
BIG = ["lora:gpu-1.7b"]


def done(system, split):
    return (PREDS / split / (system.replace(":", "_") + ".json")).exists()


def get(systems, split, rows):
    """One list of answers per seed."""
    return [answers(s, split, rows) for s in systems]


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def fmt(ci, sign=False):
    f = "{:+.1f}" if sign else "{:.1f}"
    return f"{f.format(100 * ci['point'])} [{f.format(100 * ci['lo'])}, {f.format(100 * ci['hi'])}]"


def test_summary():
    rows, names = data.load("test"), data.labels()
    choices = json.loads((ROOT / "results" / "choices.json").read_text())
    n = choices["main"]["n"]
    systems = {"Majority label": ["majority"], "Zero-shot, best prompt": [f"zero-{choices['prompt']}"],
               "8 fixed examples": [choices["few_fixed"]], "8 nearest examples": ["few-nearest"],
               f"TF-IDF + LR, {n:,} rows": [f"tfidf-n{n}-s{s}" for s in SEEDS],
               f"e5 + LR, {n:,} rows": [f"e5-n{n}-s{s}" for s in SEEDS],
               "TF-IDF + LR, all rows": ["tfidf"], "e5 + LR, all rows": ["e5"],
               f"**LoRA, {n:,} rows**": MAIN,
               "**LoRA, all rows**": [s for s in FULL if done(s, "test")],
               "**LoRA, all rows + chat rows**": CHAT,
               "LoRA, all rows, 3 seeds (GPU)": GPU,
               "LoRA on Qwen3-1.7B, all rows (GPU)": BIG}
    systems = {k: v for k, v in systems.items() if v and all(done(s, "test") for s in v)}
    gold = [r["intent"] for r in rows]
    boot = Bootstrap([r["id"] for r in rows], gold, names)
    lora = get(MAIN, "test", rows)
    full_names = [s for s in FULL if done(s, "test")]
    full = get(full_names, "test", rows)
    chat = get(CHAT, "test", rows) if done(CHAT[0], "test") else None
    out, by_lang = {}, {}
    for lang in LANG_NAMES:
        at = [i for i, r in enumerate(rows) if r["lang"] == lang]
        by_lang[lang] = (at, Bootstrap([rows[i]["id"] for i in at], [gold[i] for i in at], names))
    for name, members in systems.items():
        preds = get(members, "test", rows)
        o = {"files": [f"results/preds/test/{m.replace(':', '_')}.json" for m in members],
             "macro_f1": boot.ci(preds), "accuracy": boot.ci(preds, "accuracy"),
             "each_seed": [round(boot.point(p), 4) for p in preds],
             "per_language": {l: {m: b.ci([[p[i] for i in at] for p in preds], m) for m in ("macro_f1", "accuracy")}
                              for l, (at, b) in by_lang.items()}}
        if members != MAIN:
            o["lora_gain"] = boot.diff(lora, preds)
            o["lora_gain_accuracy"] = boot.diff(lora, preds, "accuracy")
        if full and members != full_names:
            o["full_lora_gain"] = boot.diff(full, preds)
        if chat and members != CHAT:
            o["chat_lora_gain"] = boot.diff(chat, preds)
            o["chat_lora_gain_accuracy"] = boot.diff(chat, preds, "accuracy")
        out[name] = o
    main = table(["System", "Macro-F1", "Accuracy", "Gain of LoRA 8,000", "Gain of LoRA all rows",
                  "Gain of LoRA all + chat rows", "Same, accuracy", "Hindi acc.", "Telugu acc."],
                 [[k, fmt(o["macro_f1"]), fmt(o["accuracy"]), fmt(o["lora_gain"], True) if "lora_gain" in o else "",
                   fmt(o["full_lora_gain"], True) if "full_lora_gain" in o else "",
                   *(fmt(o[g], True) if g in o else "" for g in ("chat_lora_gain", "chat_lora_gain_accuracy")),
                   *(f"{100 * o['per_language'][l]['accuracy']['point']:.1f}" for l in LANG_NAMES)]
                  for k, o in out.items()])
    systems_out, out = out, {}
    low = ""
    if all(done(m, "test") for m in LOW):
        mine, low_out, lines = get(LOW, "test", rows), {}, []
        for name, members in (("TF-IDF + LR", [f"tfidf-n500-s{s}" for s in SEEDS]), ("e5 + LR", [f"e5-n500-s{s}" for s in SEEDS]),
                              ("**LoRA**", LOW)):
            preds = get(members, "test", rows)
            low_out[name] = o = {"macro_f1": boot.ci(preds), "accuracy": boot.ci(preds, "accuracy")}
            if members != LOW:
                o["lora_gain"], o["lora_gain_accuracy"] = boot.diff(mine, preds), boot.diff(mine, preds, "accuracy")
            lines.append([name, fmt(o["macro_f1"]), fmt(o["accuracy"]),
                          *(fmt(o[g], True) if g in o else "" for g in ("lora_gain", "lora_gain_accuracy"))])
        out["500 rows"] = low_out
        low = table(["500 training rows", "Macro-F1", "Accuracy", "LoRA gain, macro-F1", "LoRA gain, accuracy"], lines)
        # where the gain comes from: average F1 of the rarest, middle and most common third of the labels
        f1 = {k: [scores(gold, p, names)["per_class"] for p in get(m, "test", rows)]
              for k, m in (("e5", [f"e5-n500-s{s}" for s in SEEDS]), ("lora", LOW))}
        size = {l: c["support"] for l, c in f1["lora"][0].items() if c["support"]}
        thirds = []
        for part in np.array_split(sorted(size, key=size.get), 3):
            e5, mine = (100 * np.mean([c[l]["f1"] for c in f1[k] for l in part]) for k in ("e5", "lora"))
            thirds.append([f"{len(part)} labels with {size[part[0]]} to {size[part[-1]]} test rows", f"{e5:.1f}", f"{mine:.1f}"])
        low += "\n\n" + table(["500 training rows, average F1", "e5 + LR", "LoRA"], thirds)
    # per label, averaged over seeds
    per = {}
    for l in names:
        c = [scores(gold, p, names)["per_class"].get(l) for p in (full or lora)]
        if c[0] and c[0]["support"]:
            per[l] = {"support": c[0]["support"], "f1": sum(x["f1"] for x in c) / len(c)}
    worst = sorted(per, key=lambda l: per[l]["f1"])
    labels = table(["Label", "Test rows", "F1"], [[l, per[l]["support"], f"{100 * per[l]['f1']:.1f}"] for l in worst])
    return {"systems": systems_out, **out, "per_label": per}, main, low, labels


def gpu_table():
    """The GPU runs against the systems trained on the same rows."""
    rows, names = data.load("test"), data.labels()
    boot = Bootstrap([r["id"] for r in rows], [r["intent"] for r in rows], names)
    mine = {"LoRA, 3 seeds": GPU, "LoRA on Qwen3-1.7B": BIG}
    others = {"8 nearest examples": ["few-nearest"], "TF-IDF + LR": ["tfidf"], "e5 + LR": ["e5"], "LoRA, laptop seed": FULL[:1],
              "LoRA + chat rows": CHAT, "LoRA, 3 seeds": GPU}
    out, lines = {}, []
    for name, members in mine.items():
        if not all(done(m, "test") for m in members):
            continue
        preds = get(members, "test", rows)
        for other, theirs in others.items():
            if theirs == members or not all(done(m, "test") for m in theirs):
                continue
            their = get(theirs, "test", rows)
            f1, acc = boot.diff(preds, their), boot.diff(preds, their, "accuracy")
            out[f"{name} minus {other}"] = {"macro_f1": f1, "accuracy": acc}
            lines.append([name, other, fmt(f1, True), fmt(acc, True)])
    return out, table(["GPU run", "Compared with", "Gain, macro-F1", "Gain, accuracy"], lines) if lines else ""


def tune_tables():
    rows, names = data.load("tune"), data.labels()
    boot = Bootstrap([r["id"] for r in rows], [r["intent"] for r in rows], names)
    curve, points = [], {}
    choices = json.loads((ROOT / "results" / "choices.json").read_text())
    for n in (500, 2000, 8000, "all"):
        line = [f"{n:,}" if n != "all" else "21,616"]
        lora = {500: LOW, 2000: [f"lora:sweep-{choices['lora']}"], 8000: MAIN, "all": FULL}[n]
        sets = {"tfidf": [f"tfidf-n{n}-s{s}" for s in SEEDS], "e5": [f"e5-n{n}-s{s}" for s in SEEDS], "lora": lora}
        for kind, members in sets.items():
            members = [m for m in members if done(m, "tune")]
            if not members:
                line.append("")
                continue
            ci = boot.ci(get(members, "tune", rows))
            points.setdefault(kind, []).append({"n": 21616 if n == "all" else n, "seeds": len(members), **ci})
            line.append(fmt(ci))
        curve.append(line)
    sweep = []
    for f in sorted((ROOT / "results" / "runs").glob("sweep-*.json"), key=lambda f: json.loads(f.read_text())["trainable_params"]):
        i = json.loads(f.read_text())
        sweep.append([i["rank"], {"qv": "query, value", "all": "all seven"}[i["targets"]], f"{i['lr']:g}",
                      f"{i['trainable_params'] / 1e6:.1f}M", fmt(boot.ci(answers(f"lora:{f.stem}", "tune", rows))),
                      f"{i['seconds'] / 60:.0f} min"])
    for kind in [f.stem for p in ("zero-*", "few-*") for f in sorted((PREDS / "tune").glob(p + ".json"))]:
        if done(kind, "tune"):
            points[kind] = boot.ci(answers(kind, "tune", rows))
    prompts = [[k, fmt(points[k])] for k in points if k.startswith(("zero", "few"))]
    return points, table(["Prompt", "Macro-F1"], prompts), table(["Training rows", "TF-IDF + LR", "e5 + LR", "LoRA"], curve), \
        table(["Rank", "Projections", "Learning rate", "Trained weights", "Macro-F1", "Training time"], sweep)


def general_table():
    from .general import FLORES, PER_LANG, base_file
    rows, raw = [], {}
    # the same 200 questions in every language, so questions are resampled, not single answers
    draw = np.random.default_rng(0).integers(0, PER_LANG, (10_000, PER_LANG))
    for f in sorted((ROOT / "results" / "general").glob("*.json")):
        d, base = json.loads(f.read_text()), json.loads(base_file(f.stem).read_text())["belebele"]
        raw[f.stem] = {"belebele": {l: sum(v) / len(v) for l, v in d["belebele"].items()}, "text_loss": d["text_loss"]}
        change = np.mean([np.subtract(d["belebele"][l], base[l], dtype=float) for l in FLORES], axis=0)
        lo, hi = np.percentile(change[draw].mean(axis=1), [2.5, 97.5])
        raw[f.stem]["reading_change"] = ci = {"point": float(change.mean()), "lo": float(lo), "hi": float(hi)}
        rows.append([f.stem, *(f"{100 * raw[f.stem]['belebele'][l]:.1f}" for l in FLORES),
                     "" if f.stem.startswith("base") else fmt(ci, True), *(f"{d['text_loss'][l]:.2f}" for l in FLORES)])
    return raw, table(["Model", "Reading en", "hi", "te", "Average change", "Text loss en", "hi", "te"], rows)


def main():
    summary, parts = {}, []
    summary["tune"], prompts, curve, sweep = tune_tables()
    parts += ["## Prompts (tune split)", prompts, "## Learning curve (tune split, macro-F1)", curve, "## LoRA settings (tune split, 2,000 rows)", sweep]
    if all(done(m, "test") for m in MAIN):
        t, main_table, low, labels = test_summary()
        summary["test"] = t
        t["gpu"], gpu = gpu_table()
        parts = ["## Test", main_table, *(["## Test, GPU runs with all rows", gpu] if gpu else []), *(["## Test, 500 training rows", low] if low else []), *parts, "## LoRA with all rows, per label, worst first (test)", labels]
    if (ROOT / "results" / "general").exists():
        summary["general"], g = general_table()
        parts += ["## General ability", g]
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    text = "# Tables\n\nWritten by `python -m indiclora.report` from the stored answers.\n\n" + "\n\n".join(parts) + "\n"
    Path(ROOT / "results" / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
