"""Cleaning rules on hand-made rows, then the same promises on the real files if they are built."""
import itertools

import pytest

from indiclora import data


def row(i, split, text, lang="hi", intent="x"):
    return {"id": i, "lang": lang, "text": text, "intent": intent, "split": split}


def test_normalise_keeps_vowel_signs():
    # कि, की and का differ only in the vowel sign. A \w-based cleaner would merge them.
    assert len({data.normalise(w) for w in ("कि", "की", "का", "क")}) == 4
    assert data.normalise("  Alarm, सेट  करो! ") == "alarm सेट करो"
    assert data.normalise("మోడ్\u200cని") == data.normalise("మోడ్ని")


def test_clean_removes_each_kind_of_leak():
    rows = [
        row("1", "test", "सुबह सात बजे का अलार्म सेट करो"),
        row("2", "dev", "आज मौसम कैसा है"),
        row("3", "train", "सुबह सात बजे का अलार्म सेट करो!"),     # same sentence as test
        row("4", "train", "कृपया मुझे जगा देना"),                 # different words, same English source as test
        row("5", "train", "सुबह सात बजे का अलार्म सेट करोो"),      # one character away from test
        row("6", "train", "आज मौसम कैसा है"),                    # same sentence as dev
        row("7", "train", "रसोई की लाइट बंद कर दो"),              # fine
        row("8", "train", "रसोई की लाइट बंद कर दो"),              # repeats row 7
    ]
    english = {str(i): f"source {i}" for i in range(1, 9)} | {"4": "source 1"}
    splits, removed = data.clean(rows, english)
    assert [r["id"] for r in splits["train"]] == ["7"]
    assert removed["train"] == {"same sentence": 2, "same English source": 1, "near-duplicate": 1,
                                "repeated inside the split": 1}
    assert len(splits["test"]) == 1                              # test is never changed


def test_subsets_are_nested_balanced_and_repeatable():
    rows = [row(str(i), "train", f"t{i}", lang) for i in range(100) for lang in ("hi", "te")]
    small, big = data.subset(rows, 20, seed=1), data.subset(rows, 60, seed=1)
    key = lambda rs: {(r["lang"], r["id"]) for r in rs}
    assert key(small) < key(big)
    assert sum(r["lang"] == "hi" for r in small) == 10
    assert key(small) == key(data.subset(rows, 20, seed=1)) != key(data.subset(rows, 20, seed=2))
    assert data.data_hash(small) == data.data_hash(small[::-1]) != data.data_hash(big)


built = pytest.mark.skipif(not (data.CLEAN / "test.jsonl").exists(), reason="run: python -m indiclora.data")


@built
def test_real_splits_do_not_overlap():
    s = {k: data.load(k) for k in ("train", "tune", "gate", "test")}
    english = data.read_raw(data.download())[1]
    for a, b in itertools.combinations(s, 2):
        for key in (lambda r: r["id"], lambda r: (r["lang"], data.normalise(r["text"])), lambda r: english[r["id"]]):
            assert not {key(r) for r in s[a]} & {key(r) for r in s[b]}
    assert len(s["test"]) == 2 * 2974


@built
def test_real_train_has_no_near_duplicate_of_held_out():
    train, held_out = data.load("train"), data.load("tune") + data.load("gate") + data.load("test")
    for lang in ("hi", "te"):
        a = [data.normalise(r["text"]) for r in train if r["lang"] == lang]
        b = [data.normalise(r["text"]) for r in held_out if r["lang"] == lang]
        assert not data.near_duplicates(a, b)
