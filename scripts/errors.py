"""Where does the adapter fail? Writes results/errors.json and prints a summary.

    python scripts/errors.py --system lora:main-s0 --split test
"""
import argparse
import collections
import json

import numpy as np

from indiclora import ROOT, data
from indiclora.predict import answers, key, path_for


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", default="lora:main-s0")
    p.add_argument("--split", default="test")
    p.add_argument("--versus", default="e5")
    a = p.parse_args()
    rows = data.load(a.split)
    pred = answers(a.system, a.split, rows)
    other = answers(a.versus, a.split, rows)
    conf = json.loads(path_for(a.system, a.split).read_text())["confidence"]
    ok = np.array([r["intent"] == q for r, q in zip(rows, pred)])
    c = np.array([conf[key(r)] for r in rows])
    agree = np.array([r["agree"] if r["agree"] is not None else 1.0 for r in rows])
    out = {"system": a.system, "split": a.split, "wrong": int((~ok).sum()), "rows": len(rows)}

    pairs = collections.Counter(tuple(sorted((r["intent"], q))) for r, q in zip(rows, pred) if r["intent"] != q)
    out["top_confusions"] = [[*k, v] for k, v in pairs.most_common(12)]
    out["same_area"] = float(np.mean([r["intent"].split("_")[0] == q.split("_")[0]
                                      for r, q in zip(rows, pred) if r["intent"] != q]))
    out["error_rate_by_reviewer_agreement"] = {
        name: {"rows": int(m.sum()), "error_rate": float((~ok[m]).mean())}
        for name, m in (("all reviewers agree", agree == 1), ("some doubt", (agree < 1) & (agree >= 0.5)),
                        ("most reject the label", agree < 0.5)) if m.any()}
    out["confidence"] = [{"at_least": t, "answered": float((c >= t).mean()), "accuracy": float(ok[c >= t].mean())}
                         for t in (0, 0.5, 0.8, 0.95)]
    both = {(l, i): o for l, i, o in ((r["lang"], r["id"], o) for r, o in zip(rows, ok))}
    ids = {r["id"] for r in rows}
    if all((l, i) in both for l in ("hi", "te") for i in ids):
        out["same_sentence"] = {"both right": 0, "only Hindi right": 0, "only Telugu right": 0, "both wrong": 0}
        for i in ids:
            h, t = both["hi", i], both["te", i]
            out["same_sentence"]["both right" if h and t else "only Hindi right" if h else
                                 "only Telugu right" if t else "both wrong"] += 1
    o_ok = np.array([r["intent"] == q for r, q in zip(rows, other)])
    out[f"versus_{a.versus}"] = {"only this right": int((ok & ~o_ok).sum()), "only the other right": int((~ok & o_ok).sum()),
                                 "both wrong": int((~ok & ~o_ok).sum())}
    wrong = sorted((r["lang"], r["intent"], q, round(float(x), 2), r["agree"], r["text"])
                   for r, q, x, k in zip(rows, pred, c, ok) if not k)
    out["examples"] = [dict(zip(("lang", "gold", "predicted", "confidence", "agree", "text"), w)) for w in wrong[::max(1, len(wrong) // 60)]]
    (ROOT / "results" / "errors.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
    for e in out["examples"]:
        print(*e.values(), sep=" | ")


if __name__ == "__main__":
    main()
