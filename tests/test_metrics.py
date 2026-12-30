"""Metrics against cases worked out by hand."""
import numpy as np
import pytest

from indiclora.metrics import Bootstrap, scores

L = ["a", "b", "c"]


def test_scores_by_hand():
    gold = ["a", "a", "a", "b", "b"]
    pred = ["a", "a", "b", "b", "c"]
    # a: TP 2, FP 0, FN 1 -> F1 = 4/5.  b: TP 1, FP 1, FN 1 -> 1/2.  c is never correct and not in gold, so not averaged.
    s = scores(gold, pred, L)
    assert s["per_class"]["a"]["f1"] == pytest.approx(0.8)
    assert s["per_class"]["b"]["f1"] == pytest.approx(0.5)
    assert s["per_class"]["c"] == {"support": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert s["macro_f1"] == pytest.approx(0.65)
    assert s["accuracy"] == pytest.approx(0.6)


def test_macro_f1_exposes_a_majority_guesser():
    gold = ["a"] * 98 + ["b", "c"]
    s = scores(gold, ["a"] * 100, L)
    assert s["accuracy"] == 0.98
    assert s["macro_f1"] == pytest.approx((2 * 98 / 198) / 3)     # about 0.33


def test_matches_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    gold, pred = [[L[i] for i in rng.integers(0, 3, 200)] for _ in range(2)]
    assert scores(gold, pred, L)["macro_f1"] == pytest.approx(f1_score(gold, pred, average="macro"))


def test_bootstrap_sample_equals_direct_computation():
    ids, gold, pred = ["1", "2", "3", "4"], ["a", "b", "a", "b"], ["a", "b", "b", "b"]
    b = Bootstrap(ids, gold, L, iters=50, seed=3)
    for w, value in zip(b.w.astype(int), b.samples(pred)):
        idx = np.repeat(np.arange(4), w)
        assert value == pytest.approx(scores([gold[i] for i in idx], [pred[i] for i in idx], L)["macro_f1"])


def test_translations_are_resampled_together():
    # The same 200 sentences in two languages with identical outcomes hold no more information than one language.
    rng = np.random.default_rng(0)
    gold = [L[i] for i in rng.integers(0, 3, 200)]
    pred = [g if rng.random() < 0.7 else "a" for g in gold]
    ids = [str(i) for i in range(200)]
    one = Bootstrap(ids, gold, L, seed=1).ci(pred, "accuracy")
    two = Bootstrap(ids * 2, gold * 2, L, seed=1).ci(pred * 2, "accuracy")
    naive = Bootstrap([str(i) for i in range(400)], gold * 2, L, seed=1).ci(pred * 2, "accuracy")
    width = lambda c: c["hi"] - c["lo"]
    assert width(two) == pytest.approx(width(one))
    assert width(naive) < 0.8 * width(two)


def test_paired_difference():
    ids = [str(i) for i in range(300)]
    gold = ["a", "b", "c"] * 100
    good = [g if i % 10 else "a" for i, g in enumerate(gold)]
    bad = [g if i % 3 else "a" for i, g in enumerate(gold)]
    b = Bootstrap(ids, gold, L, iters=2000)
    same = b.diff(good, good)
    assert (same["point"], same["lo"], same["hi"]) == (0, 0, 0)
    ahead = b.diff(good, [("b" if i % 4 == 0 else g) for i, g in enumerate(gold)])
    assert ahead["lo"] > 0
    assert b.diff(good, [good, good])["point"] == 0               # several seeds are averaged
