"""Release gate: may this adapter replace the system in use?

    python -m indiclora.gate --candidate lora:main-s0 --incumbent e5

Exit code 0 means accept, 1 means refuse. The rule was fixed in PLAN.md before any result was seen.
It is judged on the "gate" split, which is used for nothing else.
"""
import argparse
import json
import sys

import numpy as np

from . import LANGS, ROOT, data
from .metrics import ITERS, Bootstrap, scores
from .predict import answers, key

RULE = {
    "min_gain": 0.0,           # lower bound of (new - old) macro-F1 must be above this
    "language_margin": 0.02,   # lower bound of the accuracy change must be above -0.02 in every language
    "label_min_rows": 30,      # labels with at least this many rows ...
    "label_max_drop": 0.20,    # ... may not lose more F1 than this
    "general_max_drop": 0.05,  # reading-comprehension accuracy may not fall more than this below the base model
}


def decide(rows, new, old, labels, general=None, rule=RULE, iters=ITERS):
    """Return (accepted, checks). `general` is {"base": [0/1...], "candidate": [0/1...]} or None if not run."""
    gold = [r["intent"] for r in rows]
    checks = []

    d = Bootstrap([r["id"] for r in rows], gold, labels, iters).diff(new, old)
    checks.append(("macro-F1 is better", d["lo"] > rule["min_gain"],
                   f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"))

    for lang in sorted({r["lang"] for r in rows}):
        at = [i for i, r in enumerate(rows) if r["lang"] == lang]
        pick = lambda xs: [xs[i] for i in at]
        d = Bootstrap([rows[i]["id"] for i in at], pick(gold), labels, iters).diff(pick(new), pick(old), "accuracy")
        checks.append((f"no loss in {lang}", d["lo"] > -rule["language_margin"],
                       f"accuracy {d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"))

    a, b = scores(gold, old, labels)["per_class"], scores(gold, new, labels)["per_class"]
    drops = {l: a[l]["f1"] - b[l]["f1"] for l in a if a[l]["support"] >= rule["label_min_rows"]}
    worst = max(drops, key=drops.get) if drops else None
    checks.append(("no label collapses", not drops or drops[worst] <= rule["label_max_drop"],
                   f"worst change {-drops[worst]:+.3f} ({worst})" if drops else "no label has enough rows"))

    if general is None:
        checks.append(("general ability kept", False, "not measured: run python -m indiclora.general"))
    else:
        change = float(np.mean(general["candidate"]) - np.mean(general["base"]))
        checks.append(("general ability kept", change >= -rule["general_max_drop"], f"reading {change:+.3f}"))
    return all(ok for _, ok, _ in checks), checks


def general_results(system):
    """Stored answers of the base model and the candidate on the reading questions, or None."""
    from .general import base_file
    folder = ROOT / "results" / "general"
    base, cand = base_file(system), folder / (system.replace(":", "_") + ".json")
    if not (base.exists() and cand.exists()):
        return None
    flat = lambda f: [x for lang in ("en", *LANGS) for x in json.loads(f.read_text())["belebele"][lang]]
    return {"base": flat(base), "candidate": flat(cand)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", required=True)
    p.add_argument("--incumbent", required=True)
    a = p.parse_args()
    rows = data.load("gate")
    ok, checks = decide(rows, answers(a.candidate, "gate", rows), answers(a.incumbent, "gate", rows), data.labels(),
                        general_results(a.candidate))
    for name, passed, detail in checks:
        print(f"{'pass' if passed else 'FAIL'}  {name:24} {detail}")
    print("ACCEPT" if ok else "REFUSE", f"{a.candidate} over {a.incumbent}")
    out = ROOT / "results" / "gate" / f"{a.candidate}_over_{a.incumbent}.json".replace(":", "_")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"candidate": a.candidate, "incumbent": a.incumbent, "accepted": ok, "rule": RULE,
                               "checks": [{"check": n, "passed": bool(s), "detail": t} for n, s, t in checks]},
                              indent=2) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
