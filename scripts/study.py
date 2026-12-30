"""Run the whole study in order. Finished steps are skipped, so it can be stopped and restarted.

    python scripts/study.py tune     # baselines and the LoRA sweep, scored on tune
    python scripts/study.py choose   # write results/choices.json
    python scripts/study.py curve    # LoRA at the chosen setting: learning curve and three seeds
    python scripts/study.py pilot    # does mixing in ordinary chat protect general ability?
    python scripts/study.py full     # LoRA on all training rows, without and with chat rows mixed in
    python scripts/study.py final    # gate split, general ability, then test (once)

Each step is its own process. Set HEAVY to a command prefix to run every step through it, for example
a lock that allows one heavy job at a time.
"""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = tuple(p + c for p in ("plain", "indic", "described") for c in ("", "+cal"))   # +cal: calibrated
C_GRID = (1, 10, 100, 1000)
SEEDS = (0, 1, 2)
CURVE = (500, 2000, 8000)
MAIN_ROWS = 8000
# Small sweep with 2,000 rows, one change at a time, then the best of each together
SWEEP = {"r4": dict(rank=4), "r16": dict(rank=16), "r64": dict(rank=64), "lr5": dict(rank=16, lr=5e-4),
         "lr10": dict(rank=16, lr=1e-3), "all": dict(rank=16, lr=5e-4, targets="all")}


def step(module, *args):
    cmd = shlex.split(os.environ.get("HEAVY", "")) + [sys.executable, "-u", "-m", f"indiclora.{module}", *map(str, args)]
    print("+", " ".join(cmd[-len(args) - 2:]), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def predict(system, split, *args):
    if system.startswith("few-"):
        args += ("--batch-size", 8)      # long prompts: the attention cache of 32 rows does not fit in 7 GB
    step("predict", "--system", system, "--split", split, *args)


def lora(name, **cfg):
    if not (ROOT / "runs" / name / "run.json").exists():
        step("train", "--name", name, *[x for k, v in cfg.items() for x in (f"--{k}", v)])
    predict(f"lora:{name}", "tune")


def pilot():
    """Do a few ordinary chat rows protect general ability? 2,000 intent rows, 300 chat rows."""
    c = {**json.loads((ROOT / "results" / "choices.json").read_text())["main"], "n": 2000}
    lora("pilot-replay300", **c, **{"replay": 300, "micro-batch": 4})
    step("general", "--run", "pilot-replay300")


def tune():
    predict("majority", "tune")
    for p in PROMPTS:
        predict(f"zero-{p}", "tune")
    for system in ("tfidf", "e5"):
        for c in C_GRID:
            predict(system, "tune", "--C", c, "--tag", f"C{c}")
    for name, cfg in SWEEP.items():
        lora(f"sweep-{name}", n=2000, **cfg)


def tune_score(system):
    from indiclora import data, predict as p
    from indiclora.metrics import scores
    rows = data.load("tune")
    return scores([r["intent"] for r in rows], p.answers(system, "tune", rows), data.labels())["macro_f1"]


def choose():
    prompts = {p: round(tune_score(f"zero-{p}"), 4) for p in PROMPTS}
    best = {s: {str(c): round(tune_score(f"{s}-C{c}"), 4) for c in C_GRID} for s in ("tfidf", "e5")}
    sweep = {name: round(tune_score(f"lora:sweep-{name}"), 4) for name in SWEEP}
    out = {"prompt": max(prompts, key=prompts.get), "prompt_scores": prompts,
           "C": {s: int(max(v, key=v.get)) for s, v in best.items()}, "C_scores": best,
           "lora": max(sweep, key=sweep.get), "lora_scores": sweep, "main": {"n": MAIN_ROWS, **SWEEP[max(sweep, key=sweep.get)]}}
    (ROOT / "results" / "choices.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    # few-shot prompts build on the chosen zero-shot prompt
    for system in ("few-fixed", "few-fixed+cal", "few-nearest"):
        predict(system, "tune")
    out["few_fixed"] = max(("few-fixed", "few-fixed+cal"), key=tune_score)
    (ROOT / "results" / "choices.json").write_text(json.dumps(out, indent=2) + "\n")
    # classical models with the same amounts of data as LoRA
    for system in ("tfidf", "e5"):
        for n in (*CURVE, 0):
            for seed in SEEDS if n else (0,):
                predict(system, "tune", "--C", out["C"][system], "--train-rows", n, "--seed", seed,
                        "--tag", f"n{n or 'all'}-s{seed}")


def curve():
    """LoRA at the chosen setting: three seeds with 8,000 rows, one run each with 500 and 2,000."""
    c = json.loads((ROOT / "results" / "choices.json").read_text())["main"]
    # 500 rows get 12 epochs, so that they see as many steps (375) as 2,000 rows get in 3
    for s in SEEDS:
        lora(f"n500-s{s}", **{**c, "n": 500, "epochs": 12, "seed": s})
    for s in SEEDS:
        lora(f"main-s{s}", **c, seed=s)


def full():
    """LoRA on all training rows, one seed, without and with ordinary chat mixed in (about an hour each on an M5)."""
    c = {**json.loads((ROOT / "results" / "choices.json").read_text())["main"], "n": 21616}
    lora("full-s0", **c)
    lora("release", **c, **{"replay": 3000, "micro-batch": 4})
    for name in ("full-s0", "release"):
        step("general", "--run", name)
        for split in ("gate", "test"):
            predict(f"lora:{name}", split)


def final():
    c = json.loads((ROOT / "results" / "choices.json").read_text())
    systems = [("majority", ()), (f"zero-{c['prompt']}", ()), (c["few_fixed"], ()), ("few-nearest", ())]
    systems += [(s, ("--C", c["C"][s])) for s in ("tfidf", "e5")]
    systems += [(f"lora:main-s{s}", ()) for s in SEEDS]
    # a deliberately bad adapter for the gate: same setting, every label replaced by a random one
    bad = {**c["main"], "n": 2000, "shuffle-labels": 1.0}
    if not (ROOT / "runs" / "bad" / "run.json").exists():
        step("train", "--name", "bad", *[x for k, v in bad.items() for x in (f"--{k}", v)])
    predict("lora:bad", "gate")
    for name in ("bad", "n500-s0"):
        step("general", "--run", name)
    predict("lora:n500-s0", "gate")
    step("general")
    for s in SEEDS:
        step("general", "--run", f"main-s{s}")
    for split in ("gate", "test"):
        for system, args in systems:
            predict(system, split, *args)
    # equal data: the classical models with exactly the rows the LoRA runs had
    for n in (MAIN_ROWS, 500):
        for s in ("tfidf", "e5"):
            for seed in SEEDS:
                predict(s, "test", "--C", c["C"][s], "--train-rows", n, "--seed", seed, "--tag", f"n{n}-s{seed}")
    for seed in SEEDS:
        predict(f"lora:n500-s{seed}", "test")


if __name__ == "__main__":
    {"tune": tune, "choose": choose, "curve": curve, "pilot": pilot, "full": full, "final": final}[sys.argv[1]]()
