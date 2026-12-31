"""The gate must accept a real improvement and refuse everything else."""
import random

import pytest

from indiclora.gate import decide

LABELS = [f"l{i}" for i in range(10)]
ROWS = [{"id": str(i), "lang": lang, "intent": LABELS[i % 10]} for i in range(800) for lang in ("hi", "te")]
def test_reading_is_compared_with_the_model_the_run_started_from():
    from indiclora.general import base_file
    assert base_file("lora_gpu-s0").name == base_file().name == "base.json"
    assert base_file("lora_gpu-1.7b").name == base_file("Qwen/Qwen3-1.7B").name == "base-1.7b.json"


GENERAL = {"base": [1, 0] * 100, "candidate": [1, 0] * 100}


def system(accuracy, seed=0, change=lambda row, pred: pred):
    rng = random.Random(seed)
    return [change(r, r["intent"] if rng.random() < accuracy else rng.choice(LABELS)) for r in ROWS]


def verdict(new, old, general=GENERAL):
    ok, checks = decide(ROWS, new, old, LABELS, general, iters=1000)
    return ok, [name for name, passed, _ in checks if not passed]


def test_accepts_a_clear_improvement():
    assert verdict(system(0.90, 1), system(0.75, 2)) == (True, [])


def test_refuses_a_worse_adapter():
    ok, failed = verdict(system(0.60, 1), system(0.75, 2))
    assert not ok and "macro-F1 is better" in failed


def test_refuses_no_change():
    same = system(0.8)
    assert verdict(same, same) == (False, ["macro-F1 is better"])


def test_refuses_a_gain_too_small_to_trust():
    old = system(0.80, 1)
    new = list(old)
    wrong = [i for i, r in enumerate(ROWS) if old[i] != r["intent"]]
    right = [i for i, r in enumerate(ROWS) if old[i] == r["intent"]]
    for i in wrong[:62]:
        new[i] = ROWS[i]["intent"]
    for i in right[:60]:
        new[i] = LABELS[0]
    assert not verdict(new, old)[0]


def test_refuses_when_one_language_pays_for_the_other():
    old = system(0.70, 1)
    new = [r["intent"] if r["lang"] == "hi" else p for r, p in zip(ROWS, system(0.60, 2))]
    ok, failed = verdict(new, old)
    assert not ok and failed == ["no loss in te"]


def test_refuses_when_one_label_collapses():
    old = system(0.70, 1)
    new = ["l1" if r["intent"] == "l0" else r["intent"] for r in ROWS]
    ok, failed = verdict(new, old)
    assert not ok and failed == ["no label collapses"]


@pytest.mark.parametrize("general", [None, {"base": [1] * 100, "candidate": [1] * 90 + [0] * 10}])
def test_refuses_when_general_ability_is_damaged_or_unknown(general):
    assert verdict(system(0.95, 1), system(0.7, 2), general) == (False, ["general ability kept"])
