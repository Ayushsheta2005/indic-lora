"""Download MASSIVE, check it, and build splits in which no test sentence has a twin in training.

    python -m indiclora.data

Three things leak in MASSIVE if you use it as it comes:
  1. the same sentence appears in train and test (short commands repeat);
  2. two ids can share one English source, so train holds a second translation of a test sentence;
  3. sentences that differ by a word or a spelling.
The official test set is kept whole, so numbers stay comparable with published ones. The rows that
leak are removed from dev and train instead. Dev is then cut into "tune" and "gate" (see `half`).
"""
import collections
import hashlib
import json
import random
import tarfile
import unicodedata
import urllib.request

from . import LANGS, ROOT

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
NEAR_DUP = 0.90  # cosine of character n-gram counts


def normalise(text):
    """Key for comparing sentences: no case, punctuation, joiners or spacing.

    Keeps Unicode letters, marks and digits. `\\w` would not do: it drops the vowel signs of Indian
    scripts, so different words would become equal.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u200c", "").replace("\u200d", "")
    kept = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return " ".join(kept.split())


def download():
    path = RAW / "massive-1.1.tar.gz"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        print("downloading", URL)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{path} has SHA-256 {digest}, expected {SHA256}")
    return path


def read_raw(path):
    """Rows for our languages, plus the English source sentence for every id."""
    rows, english = [], {}
    with tarfile.open(path) as tar:
        for lang, code in {**LANGS, "en": "en-US"}.items():
            for line in tar.extractfile(f"1.1/data/{code}.jsonl"):
                r = json.loads(line)
                if lang == "en":
                    english[r["id"]] = normalise(r["utt"])
                    continue
                votes = [j["intent_score"] for j in r["judgments"]]
                rows.append({"id": r["id"], "lang": lang, "text": r["utt"], "intent": r["intent"],
                             "split": r["partition"],
                             # share of the dataset's own reviewers who said the text fits the intent
                             "agree": round(sum(v == 1 for v in votes) / len(votes), 2) if votes else None})
    return rows, english


def near_duplicates(candidates, protected, threshold=NEAR_DUP):
    """Indices of candidate texts whose closest protected text is at least `threshold` similar."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    if not candidates or not protected:
        return set()
    # no IDF: the similarity of two sentences must not depend on what else is in the set
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, use_idf=False)
    b = vec.fit_transform(protected)
    a = vec.transform(candidates)
    hits = set()
    for start in range(0, a.shape[0], 1000):
        best = (a[start:start + 1000] @ b.T).max(axis=1).toarray().ravel()
        hits |= {start + i for i, s in enumerate(best) if s >= threshold}
    return hits


def clean(rows, english):
    """Return {split: rows}, and a count of what was removed and why."""
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "dev", "test")}
    out, removed = {"test": by["test"]}, {}
    for split, protected in (("dev", by["test"]), ("train", by["test"] + by["dev"])):
        why = collections.Counter()
        texts = {(r["lang"], normalise(r["text"])) for r in protected}
        sources = {english[r["id"]] for r in protected}
        near = set()
        for lang in {r["lang"] for r in rows}:
            idx = [i for i, r in enumerate(by[split]) if r["lang"] == lang]
            hits = near_duplicates([normalise(by[split][i]["text"]) for i in idx],
                                   [normalise(r["text"]) for r in protected if r["lang"] == lang])
            near |= {idx[h] for h in hits}
        kept, seen = [], set()
        for i, r in enumerate(by[split]):
            key = (r["lang"], normalise(r["text"]))
            if key in texts:
                why["same sentence"] += 1
            elif english[r["id"]] in sources:
                why["same English source"] += 1
            elif i in near:
                why["near-duplicate"] += 1
            elif key in seen:
                why["repeated inside the split"] += 1
            else:
                seen.add(key)
                kept.append(r)
        out[split], removed[split] = kept, dict(why)
    dev = out.pop("dev")
    for name in ("tune", "gate"):
        out[name] = [{**r, "split": name} for r in dev if half(r["id"]) == name]
    return out, removed


def half(row_id):
    """Dev is cut in two by sentence id: "tune" for choosing settings, "gate" for release decisions."""
    return "gate" if hashlib.sha256(f"half-{row_id}".encode()).digest()[0] % 2 else "tune"


def data_hash(rows):
    """Order-independent fingerprint of a set of rows, logged with every run."""
    lines = sorted(f"{r['lang']}\t{r['id']}\t{r['text']}\t{r['intent']}" for r in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def load(split):
    path = CLEAN / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit("Data is not built yet. Run: python -m indiclora.data")
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def labels():
    return json.loads((CLEAN / "labels.json").read_text())


def subset(rows, n, seed):
    """n rows, half per language. Smaller subsets are contained in larger ones for the same seed."""
    if n >= len(rows):
        return list(rows)
    out = []
    langs = sorted({r["lang"] for r in rows})
    for lang in langs:
        pool = [r for r in rows if r["lang"] == lang]
        random.Random(f"{seed}-{lang}").shuffle(pool)
        out += pool[:n // len(langs)]
    return out


def main():
    rows, english = read_raw(download())
    splits, removed = clean(rows, english)
    CLEAN.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        with (CLEAN / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    names = sorted({r["intent"] for r in rows})
    (CLEAN / "labels.json").write_text(json.dumps(names, indent=1))
    report = {"source": URL, "sha256": SHA256, "labels": len(names), "removed": removed,
              "rows": {s: dict(collections.Counter(r["lang"] for r in p)) for s, p in splits.items()},
              "hash": {s: data_hash(p) for s, p in splits.items()}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
