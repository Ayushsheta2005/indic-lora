"""Try the adapter from the command line.

    python -m indiclora.demo "कल सुबह सात बजे मुझे जगा देना" "లైట్ ఆఫ్ చేయి"
    python -m indiclora.demo              # type sentences, one per line
"""
import argparse
import sys
import time

from . import ROOT
from .model import LabelTrie, classify, load_model, load_tokenizer
from .prompts import SYSTEM, chat

ADAPTER = ROOT / "adapters" / "qwen3-0.6b-indic-intent"


class IntentClassifier:
    def __init__(self, adapter=ADAPTER):
        import json
        self.tok = load_tokenizer()
        self.model = load_model(adapter)
        with open(f"{adapter}/labels.json") as f:
            self.trie = LabelTrie(self.tok, json.load(f))

    def __call__(self, texts):
        labels, conf = classify(self.model, self.tok, self.trie, [chat(SYSTEM, [], t) for t in texts])
        return list(zip(labels, conf))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="*")
    p.add_argument("--adapter", default=str(ADAPTER))
    p.add_argument("--unsure-below", type=float, default=0.5, help="flag answers with lower confidence")
    a = p.parse_args()
    clf = IntentClassifier(a.adapter)

    def show(texts):
        start = time.time()
        for t, (label, c) in zip(texts, clf(texts)):
            print(f"{label:26} {c:5.0%}  {t}" + ("   (unsure: ask the user again)" if c < a.unsure_below else ""))
        print(f"{1000 * (time.time() - start):.0f} ms", file=sys.stderr)

    if a.text:
        show(a.text)
    else:
        for line in sys.stdin:
            if line.strip():
                show([line.strip()])


if __name__ == "__main__":
    main()
