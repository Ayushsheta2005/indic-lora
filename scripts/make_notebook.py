"""Writes notebooks/train_gpu.ipynb. Edit the cells here, not in the notebook."""
import json
from pathlib import Path

CELLS = [
("md", """# Full run on a free GPU

The laptop trained one seed on all 21,616 rows. This notebook trains **three seeds**, and then the larger **Qwen3-1.7B** once, scores the test set
and writes `results/gpu_*.json`.
Runs top to bottom on a free Colab or Kaggle GPU (T4, 16 GB).

**Kaggle is the better place:** it runs in the background with your laptop closed. Free Colab stopped our first run after about 4 hours.

**Colab:** File → Upload notebook → pick this file. Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.
**Kaggle:** Create → New Notebook → File → Import Notebook. In the right panel: Accelerator → **GPU T4 x2**, Internet → **On**. Then **Save Version → Save & Run All**.
When it is done, download `gpu_results.zip` from the Output tab.

The first cell fetches the project from GitHub.
If the session is cut off, run everything again: on Colab the finished steps are kept as long as the machine is alive."""),
("code", """import os, subprocess, sys
KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ       # the /kaggle folder exists on Colab too
WORK = "/kaggle/working/indic-lora" if KAGGLE else "/content/indic-lora"
if not os.path.isdir(WORK):
    !git clone -q https://github.com/Ayushsheta2005/indic-lora {WORK}
os.chdir(WORK)
!pip install -q "transformers==TRANSFORMERS" "peft==PEFT" "accelerate>=1.10" scikit-learn
!pip install -q --no-deps -e .
!nvidia-smi --query-gpu=name,memory.total --format=csv
# continue from an earlier Kaggle run, if its output was added as input (Add Input -> Your Work)
import glob, shutil
for old in glob.glob("/kaggle/input/**/runs/gpu-*/run.json", recursive=True):
    old = old.split("/runs/gpu-")[0]
    if old.endswith(("/results", "/out")):
        continue
    for part in ("runs", "results/preds", "results/general", "results/runs"):
        for f in glob.glob(f"{old}/{part}/**/*gpu*", recursive=True):
            to = os.path.relpath(f, old)
            if not os.path.exists(to):
                os.makedirs(os.path.dirname(to), exist_ok=True)
                (shutil.copytree if os.path.isdir(f) else shutil.copy)(f, to)
print("already trained:", sorted(glob.glob("runs/gpu-*/run.json")))"""),
("md", "## Data and tests\nThe same cleaning as on the laptop. The hashes must match `results/data.json` from the repo."),
("code", """import json
before = json.load(open("results/data.json"))["hash"]
!python -m indiclora.data > /dev/null
assert json.load(open("results/data.json"))["hash"] == before, "the data differs from the laptop's"
!pip install -q pytest && python -m pytest -q
# fetch the reading questions once, before two jobs want them at the same time
!python -c "from indiclora import general as g; print([len(g.questions(l)) + len(g.sentences(l)) for l in g.FLORES])\""""),
("md", """## Train, then score at once
One job per seed and one for the larger Qwen3-1.7B. Every job trains, answers tune and test, and checks reading, so a finished seed is never lost.
With two GPUs (Kaggle) two jobs run side by side. On one T4 a seed takes 50 to 70 minutes and the larger model about 3 hours.
Run the cell again to continue after an interruption. If a loss turns into NaN, that job stops and says so."""),
("code", """import queue, threading, time, torch
EPOCHS, SEEDS, N = 3, [0, 1, 2], 21616
SETTING = f"--n {N} --epochs {EPOCHS} --rank 16 --lr 5e-4 --targets all"      # the setting chosen on the laptop
BIG = {"INDICLORA_BASE": "Qwen/Qwen3-1.7B", "INDICLORA_REVISION": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"}

def steps(name, seed, micro, batch):
    # the longest test message has 596 tokens: a batch of 128 of those does not fit on a T4 in 32 bits
    return [f"train --name {name} --seed {seed} {SETTING} --micro-batch {micro}",
            f"predict --system lora:{name} --split tune --batch-size {batch}",
            f"predict --system lora:{name} --split test --batch-size {batch}"]

jobs = queue.Queue()
for s in SEEDS:
    jobs.put((f"gpu-s{s}", {}, steps(f"gpu-s{s}", s, 16, 32) + [f"general --run gpu-s{s}"]))
jobs.put(("gpu-1.7b", BIG, steps("gpu-1.7b", 0, 4, 16)))        # delete this line if time is short

def worker(gpu):
    # one GPU per process: with two visible, the Trainer would double the batch
    while True:
        try:
            name, env, todo = jobs.get_nowait()
        except queue.Empty:
            return
        for step in todo:
            start = time.time()
            log = open(f"{name}.log", "a")
            code = subprocess.call([sys.executable, "-u", "-m", *f"indiclora.{step}".split()], stdout=log, stderr=log,
                                   env={**os.environ, **env, "CUDA_VISIBLE_DEVICES": str(gpu)})
            print(f"GPU {gpu}  {name}  {step.split()[0]}  {(time.time() - start) / 60:.0f} min  {'ok' if code == 0 else 'FAILED'}", flush=True)
            if code:
                print(open(f"{name}.log").read()[-1500:], flush=True)
                if step.startswith("train"):
                    break

workers = [threading.Thread(target=worker, args=(g,)) for g in range(torch.cuda.device_count())]
[w.start() for w in workers]
[w.join() for w in workers]
!grep -h "macro-F1" gpu-*.log"""),
("md", "## Summary"),
("code", """from indiclora import data
from indiclora.metrics import Bootstrap
from indiclora.predict import answers, path_for
rows, names = data.load("test"), data.labels()
gold = [r["intent"] for r in rows]
boot = Bootstrap([r["id"] for r in rows], gold, names)
DONE = [s for s in SEEDS if path_for(f"lora:gpu-s{s}", "test").exists()]
print("finished seeds:", DONE, "of", SEEDS)
assert DONE, "no seed has been scored; see the gpu-*.log files"
full = [answers(f"lora:gpu-s{s}", "test", rows) for s in DONE]
out = {"n": N, "epochs": EPOCHS, "seeds": DONE, "macro_f1": boot.ci(full), "accuracy": boot.ci(full, "accuracy"),
       "accuracy_by_language": {}, "gain_over": {}, "runs": [json.load(open(f"runs/gpu-s{s}/run.json")) for s in DONE]}
for lang in ("hi", "te"):
    at = [i for i, r in enumerate(rows) if r["lang"] == lang]
    b = Bootstrap([rows[i]["id"] for i in at], [gold[i] for i in at], names)
    out["accuracy_by_language"][lang] = b.ci([[p[i] for i in at] for p in full], "accuracy")
for system in ("e5", "tfidf", "few-nearest"):
    if path_for(system, "test").exists():
        out["gain_over"][system] = boot.diff(full, answers(system, "test", rows))
json.dump(out, open("results/gpu_full.json", "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=2))"""),
("code", """if path_for("lora:gpu-1.7b", "test").exists():
    big = answers("lora:gpu-1.7b", "test", rows)
    json.dump({"macro_f1": boot.ci(big), "accuracy": boot.ci(big, "accuracy"), "gain_over_0.6b": boot.diff(big, full),
               "run": json.load(open("runs/gpu-1.7b/run.json"))}, open("results/gpu_1.7b.json", "w"), indent=2)
    print(open("results/gpu_1.7b.json").read()[:600])"""),
("md", "## Take the results home\nUnzip the file in the project folder on your Mac, then run `python -m indiclora.report` there."),
("code", """os.makedirs("out", exist_ok=True)
!cp --parents gpu-*.log out/
!cp -r --parents results/gpu_*.json results/preds/*/lora_gpu* results/general/lora_gpu* results/runs/gpu* out/
for s in DONE:
    !cp -r --parents runs/gpu-s{s}/adapter runs/gpu-s{s}/run.json out/
!cp -r --parents runs/gpu-1.7b/adapter runs/gpu-1.7b/run.json out/ 2>/dev/null || true
shutil.make_archive("gpu_results", "zip", "out")
if KAGGLE:
    shutil.copy("gpu_results.zip", "/kaggle/working/"); print("Download gpu_results.zip from the Output panel")
else:
    from google.colab import files; files.download("gpu_results.zip")"""),
]


def main():
    import importlib.metadata as md
    cells = []
    for kind, src in CELLS:
        src = src.replace("TRANSFORMERS", md.version("transformers")).replace("PEFT", md.version("peft"))
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            c |= {"execution_count": None, "outputs": []}
        cells.append({"id": f"cell{len(cells)}", **c})
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    out = Path(__file__).resolve().parent.parent / "notebooks" / "train_gpu.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
