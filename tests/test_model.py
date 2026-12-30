"""Decoding and loss, on a tiny random model with a character tokeniser. No download needed."""
import pytest
import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from indiclora.model import LabelTrie, classify, label_prior
from indiclora.train import AnswerTrainer, Collator, encode

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
LABELS = ["play_music", "play_radio", "play", "alarm_set"]          # "play" is the start of two other labels


@pytest.fixture(scope="module")
def tok():
    chars = SPECIAL + [chr(i) for i in range(32, 127)] + ["\n"]
    t = Tokenizer(models.WordLevel({c: i for i, c in enumerate(chars)}, unk_token="<|endoftext|>"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token=SPECIAL[0], padding_side="left",
                                   additional_special_tokens=SPECIAL[1:])


@pytest.fixture(scope="module")
def net(tok):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, head_dim=16)
    return Qwen3ForCausalLM(cfg).eval()


TEXTS = ["wake me up at seven", "hi", "play some old hindi songs please", "radio", "stop"]


def test_always_returns_a_valid_label(net, tok):
    pred, conf = classify(net, tok, LabelTrie(tok, LABELS), TEXTS, batch_size=2)
    assert set(pred) <= set(LABELS)
    assert all(0 < c <= 1 for c in conf)


def test_batching_and_prefix_reuse_do_not_change_answers(net, tok):
    trie, prefix = LabelTrie(tok, LABELS), "<|im_start|>pick one label<|im_end|>"
    alone = [classify(net, tok, trie, [prefix + t], 1) for t in TEXTS]
    batched, conf = classify(net, tok, trie, TEXTS, batch_size=5, prefix=prefix)
    assert batched == [a[0][0] for a in alone]
    assert conf == pytest.approx([a[1][0] for a in alone], rel=1e-3)


def test_decoder_follows_the_model(tok):
    """A fake model that always wants the next character of a target must produce that target."""
    trie = LabelTrie(tok, LABELS)

    class Wants(torch.nn.Module):
        def __init__(self, target):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.ids, self.at = tok.encode(target) + [tok.convert_tokens_to_ids("<|im_end|>")], 0

        def forward(self, input_ids, **kw):
            logits = torch.zeros(len(input_ids), 1, len(tok))
            if self.at < len(self.ids):
                logits[:, 0, self.ids[self.at]] = 20
            self.at += 1
            return type("Out", (), {"logits": logits, "past_key_values": None})

    for label in LABELS:
        assert classify(Wants(label), tok, trie, ["x"], 1)[0] == [label]


def test_calibration_removes_a_constant_preference(net, tok):
    """For the empty message itself, a calibrated model has no preference left at any step."""
    trie = LabelTrie(tok, LABELS)
    prior = label_prior(net, tok, trie, ["nothing"])
    _, plain = classify(net, tok, trie, ["nothing"], 1)
    label, conf = classify(net, tok, trie, ["nothing"], 1, prior=prior)
    node, expected = trie.root, 1.0
    for t in tok.encode(label[0]) + [tok.convert_tokens_to_ids("<|im_end|>")]:
        expected, node = expected / len(node), node[t]
    assert conf[0] == pytest.approx(expected, rel=1e-3) and plain[0] != pytest.approx(expected, rel=1e-3)


def test_only_the_answer_is_scored(tok):
    e = encode(tok, {"text": "wake me", "intent": "alarm_set"})
    scored = [t for t, l in zip(e["input_ids"], e["labels"]) if l != -100]
    assert "".join(tok.convert_ids_to_tokens(scored)) == "alarm_set<|im_end|>"
    assert len(e["input_ids"]) == len(e["labels"])


def test_short_logits_give_the_same_loss_as_full_logits(net, tok):
    rows = [{"text": t, "intent": l} for t, l in zip(TEXTS, LABELS)]
    batch = Collator(tok.pad_token_id)([encode(tok, r) for r in rows])
    full = net(**batch).loss
    ours = AnswerTrainer.compute_loss(None, net, dict(batch))
    assert float(ours) == pytest.approx(float(full), rel=1e-4)


def test_micro_batches_add_up_to_the_full_batch(net, tok, tmp_path):
    """One optimiser step on 4 rows must be the same with 4 rows at once and with 2 + 2."""
    import copy

    from transformers import TrainingArguments
    rows = [encode(tok, {"text": t, "intent": l}) for t, l in zip(TEXTS, LABELS)]
    after = []
    for size in (4, 2):
        model = copy.deepcopy(net)
        args = TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=size, max_steps=1,
                                 gradient_accumulation_steps=4 // size, learning_rate=0.1, optim="sgd", use_cpu=True,
                                 max_grad_norm=0, remove_unused_columns=False, report_to=[], save_strategy="no")
        AnswerTrainer(model=model, args=args, train_dataset=rows, data_collator=Collator(tok.pad_token_id)).train()
        after.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    before = torch.cat([p.detach().flatten() for p in net.parameters()])
    assert (after[0] - before).abs().max() > 1e-4
    assert torch.allclose(after[0], after[1], atol=1e-5)


def test_replay_rows_score_the_answer_and_have_no_task_line(tok):
    from indiclora.replay import MAX_ANSWER, encode_chat
    e = encode_chat(tok, "who are you", "x" * 500)
    scored = [t for t, l in zip(e["input_ids"], e["labels"]) if l != -100]
    text = "".join(tok.convert_ids_to_tokens(e["input_ids"]))
    assert len(scored) == MAX_ANSWER and "Classify" not in text and "who are you" in text


def test_training_stops_when_the_loss_is_not_a_number(net, tok, tmp_path):
    import copy

    from transformers import TrainingArguments

    from indiclora.train import StopOnNaN
    model = copy.deepcopy(net)
    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))
    args = TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=2, max_steps=2, logging_steps=1, use_cpu=True,
                             logging_nan_inf_filter=False, remove_unused_columns=False, report_to=[], save_strategy="no")
    rows = [encode(tok, {"text": t, "intent": l}) for t, l in zip(TEXTS, LABELS)]
    with pytest.raises(FloatingPointError, match="step 1"):
        AnswerTrainer(model=model, args=args, train_dataset=rows, data_collator=Collator(tok.pad_token_id),
                      callbacks=[StopOnNaN()]).train()


def test_no_16_bit_floats_on_a_gpu_without_bfloat16(monkeypatch):
    from indiclora.model import pick_dtype
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert pick_dtype("cuda") == torch.float32
