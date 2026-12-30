"""Writes notebooks/train_gpu.ipynb. Edit the cells here, not in the notebook."""
import json
from pathlib import Path

CELLS = [
("md", """# Full run on a free GPU

The laptop trained one seed on all 21,616 rows. This notebook trains **three seeds**, and then the larger **Qwen3-1.7B** once, scores the test set
and writes `results/gpu_*.json`.
Runs top to bottom on a free Colab or Kaggle GPU (T4, 16 GB).

**Colab:** File → Upload notebook → pick this file. Runtime → Change runtime type → **T4 GPU** → Save. Then Runtime → **Run all**.
**Kaggle:** Create → New Notebook → File → Import Notebook. In the right panel: Accelerator → **GPU T4 x2**, Internet → **On**. Then Run All.

The first cell asks for `indic-lora.zip`. Make it on your Mac, inside the project folder:

```bash
git archive --format zip --output indic-lora.zip HEAD
```

On Colab an upload button appears. On Kaggle, first add the zip with *Add Input → Upload → New Dataset*.
If the session is cut off, run everything again: on Colab the finished steps are kept as long as the machine is alive."""),
("code", """import glob, os, subprocess, sys, zipfile
WORK = "/kaggle/working/indic-lora" if os.path.isdir("/kaggle") else "/content/indic-lora"
if not os.path.isdir(WORK):
    found = glob.glob("/kaggle/input/**/indic-lora.zip", recursive=True) + glob.glob("indic-lora.zip")
    folder = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)      # Kaggle may unpack the zip by itself
    if found:
        zipfile.ZipFile(found[0]).extractall(WORK)
    elif folder:
        import shutil; shutil.copytree(os.path.dirname(folder[0]), WORK)
    else:
        from google.colab import files
        name = next(iter(files.upload()))
        zipfile.ZipFile(name).extractall(WORK)
os.chdir(WORK)
!pip install -q "transformers==TRANSFORMERS" "peft==PEFT" "accelerate>=1.10" scikit-learn
!pip install -q --no-deps -e .
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
("md", "## Data and tests\nThe same cleaning as on the laptop. The hashes must match `results/data.json` from the repo."),
("code", """import json
before = json.load(open("results/data.json"))["hash"]
!python -m indiclora.data > /dev/null
assert json.load(open("results/data.json"))["hash"] == before, "the data differs from the laptop's"
!pip install -q pytest && python -m pytest -q"""),
("md", "## Time one short run first\nPrints an estimate for the full job before you commit to it."),
("code", """import time
EPOCHS, SEEDS, N = 3, [0, 1, 2], 21616
SETTING = "--rank 16 --lr 5e-4 --targets all --micro-batch 16"      # the setting chosen on the laptop
!python -m indiclora.train --name gpu-timing --n 1600 --max-steps 60 {SETTING}
t = json.load(open("runs/gpu-timing/run.json"))
steps = N * EPOCHS // 16
print(f"about {t['seconds'] / 60 * steps / 60:.0f} minutes per seed, {len(SEEDS)} seeds")"""),
("md", "## Train\nEach seed saves checkpoints. Run the cell again to continue after an interruption."),
("code", """for s in SEEDS:
    !python -m indiclora.train --name gpu-s{s} --n {N} --epochs {EPOCHS} --seed {s} {SETTING}"""),
("md", "## Score on test, once"),
("code", """for s in SEEDS:
    !python -m indiclora.predict --system lora:gpu-s{s} --split tune --batch-size 128
    !python -m indiclora.predict --system lora:gpu-s{s} --split test --batch-size 128
    !python -m indiclora.general --run gpu-s{s}"""),
("code", """from indiclora import data
from indiclora.metrics import Bootstrap
from indiclora.predict import answers, path_for
rows, names = data.load("test"), data.labels()
gold = [r["intent"] for r in rows]
boot = Bootstrap([r["id"] for r in rows], gold, names)
full = [answers(f"lora:gpu-s{s}", "test", rows) for s in SEEDS]
out = {"n": N, "epochs": EPOCHS, "seeds": SEEDS, "macro_f1": boot.ci(full), "accuracy": boot.ci(full, "accuracy"),
       "accuracy_by_language": {}, "gain_over": {}, "runs": [json.load(open(f"runs/gpu-s{s}/run.json")) for s in SEEDS]}
for lang in ("hi", "te"):
    at = [i for i, r in enumerate(rows) if r["lang"] == lang]
    b = Bootstrap([rows[i]["id"] for i in at], [gold[i] for i in at], names)
    out["accuracy_by_language"][lang] = b.ci([[p[i] for i in at] for p in full], "accuracy")
for system in ("e5", "tfidf", "few-nearest"):
    if path_for(system, "test").exists():
        out["gain_over"][system] = boot.diff(full, answers(system, "test", rows))
json.dump(out, open("results/gpu_full.json", "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=2))"""),
("md", """## Larger base model (optional)
Qwen3-1.7B with the same setting, one seed. It takes roughly three times as long as one seed above. Skip this cell if time is short."""),
("code", """BIG = "INDICLORA_BASE=Qwen/Qwen3-1.7B INDICLORA_REVISION=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
!{BIG} python -m indiclora.train --name gpu-1.7b --n {N} --epochs {EPOCHS} --seed 0 --rank 16 --lr 5e-4 --targets all --micro-batch 8
!{BIG} python -m indiclora.predict --system lora:gpu-1.7b --split tune --batch-size 64
!{BIG} python -m indiclora.predict --system lora:gpu-1.7b --split test --batch-size 64
if path_for("lora:gpu-1.7b", "test").exists():
    big = answers("lora:gpu-1.7b", "test", rows)
    json.dump({"macro_f1": boot.ci(big), "accuracy": boot.ci(big, "accuracy"), "gain_over_0.6b": boot.diff(big, full),
               "run": json.load(open("runs/gpu-1.7b/run.json"))}, open("results/gpu_1.7b.json", "w"), indent=2)
    print(open("results/gpu_1.7b.json").read()[:600])"""),
("md", "## Take the results home\nUnzip the file in the project folder on your Mac, then run `python -m indiclora.report` there."),
("code", """import shutil
os.makedirs("out", exist_ok=True)
!cp -r --parents results/gpu_*.json results/preds/*/lora_gpu* results/general/lora_gpu* results/runs/gpu* out/
for s in SEEDS:
    !cp -r --parents runs/gpu-s{s}/adapter runs/gpu-s{s}/run.json out/
!cp -r --parents runs/gpu-1.7b/adapter runs/gpu-1.7b/run.json out/ 2>/dev/null || true
shutil.make_archive("gpu_results", "zip", "out")
if os.path.isdir("/content"):
    from google.colab import files; files.download("gpu_results.zip")
else:
    shutil.copy("gpu_results.zip", "/kaggle/working/"); print("Download gpu_results.zip from the Output panel")"""),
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
