"""Train one LoRA adapter.

    python -m indiclora.train --name main-s0 --n 8000 --rank 16 --seed 0

Writes the adapter and its config to runs/<name>/. If a run was interrupted, the same command
continues from its last checkpoint.
"""
import argparse
import json
import math
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from . import BASE_MODEL, BASE_REVISION, ROOT, data
from .model import load_tokenizer, pick_device, pick_dtype
from .prompts import SYSTEM, chat

RUNS = ROOT / "runs"
TARGETS = {"qv": ["q_proj", "v_proj"],     # as in the LoRA paper; "all" takes 1.6x the time per token here
           "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
MAX_TOKENS = 192  # rows longer than this (about 1 in 100) are skipped in training; memory grows with the longest row


def encode(tok, row):
    """Token ids for prompt + answer. Only the answer is scored: everything before it is -100."""
    prompt = tok.encode(chat(SYSTEM, [], row["text"]), add_special_tokens=False)
    answer = tok.encode(row["intent"] + "<|im_end|>", add_special_tokens=False)
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


class Collator:
    """Pads on the left, so all answers end at the last position."""

    def __init__(self, pad_id, multiple=16):
        self.pad_id, self.multiple = pad_id, multiple

    def __call__(self, items):
        longest = max(len(x["input_ids"]) for x in items)
        width = -(-longest // self.multiple) * self.multiple
        def pad(seq, value):
            return [value] * (width - len(seq)) + seq
        return {"input_ids": torch.tensor([pad(x["input_ids"], self.pad_id) for x in items]),
                "attention_mask": torch.tensor([pad([1] * len(x["input_ids"]), 0) for x in items]),
                "labels": torch.tensor([pad(x["labels"], -100) for x in items])}


class AnswerTrainer(Trainer):
    """Computes logits only where the answer is.

    Qwen's vocabulary has 151,936 entries. Logits for every position of a batch would take about 1 GB;
    the answer is at most 8 tokens at the end, so we ask for those positions only.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        keep = int((labels != -100).sum(1).max()) + 1
        out = model(**inputs, logits_to_keep=keep)
        logits, target = out.logits[:, :-1].float(), labels[:, -keep + 1:]
        # Sum, then divide by the answer tokens of the whole batch. The Trainer adds up the micro-batches and
        # does not average them, so returning a mean here would double the gradient.
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                                 ignore_index=-100, reduction="sum")
        loss = loss / (num_items_in_batch if num_items_in_batch is not None else (target != -100).sum())
        return (loss, out) if return_outputs else loss


class StopOnNaN(TrainerCallback):
    """A run whose loss is no longer a number is lost. Stop it, before it is saved or scored."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        bad = [k for k in ("loss", "grad_norm") if not math.isfinite(float((logs or {}).get(k, 0)))]
        if bad:
            raise FloatingPointError(f"step {state.global_step}: {' and '.join(bad)} not finite, training stopped")


def build_model(rank, alpha, seed, device, targets):
    from transformers import AutoModelForCausalLM
    set_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=pick_dtype(device))
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                     target_modules=TARGETS[targets],
                     revision=BASE_REVISION)
    model = get_peft_model(base, cfg)          # base weights are frozen, only A and B train (in float32)
    model.config.use_cache = False
    return model


def train(name, n, rank=16, seed=0, epochs=3.0, lr=2e-4, batch_size=16, micro_batch=8, targets="qv", replay=0, max_steps=-1, shuffle_labels=0.0):
    out = RUNS / name
    if (out / "run.json").exists():
        print(f"{name}: already trained")
        return json.loads((out / "run.json").read_text())
    device = pick_device()
    tok = load_tokenizer()
    rows = data.subset(data.load("train"), n, seed)
    if shuffle_labels:                         # only used to make a deliberately bad adapter for the gate test
        import random
        rng, names = random.Random(seed), data.labels()
        rows = [{**r, "intent": rng.choice(names)} if rng.random() < shuffle_labels else r for r in rows]
    model = build_model(rank, 2 * rank, seed, device, targets)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    args = TrainingArguments(
        output_dir=str(out), num_train_epochs=epochs, max_steps=max_steps, learning_rate=lr,
        per_device_train_batch_size=micro_batch,
        gradient_accumulation_steps=batch_size // micro_batch, torch_empty_cache_steps=10, warmup_steps=0.05, lr_scheduler_type="cosine", weight_decay=0.0,
        max_grad_norm=1.0, logging_steps=20, save_steps=200, save_total_limit=1, seed=seed, data_seed=seed,
        train_sampling_strategy="group_by_length", logging_nan_inf_filter=False,
        dataloader_pin_memory=False, remove_unused_columns=False, report_to=[], disable_tqdm=True)
    examples = [e for e in (encode(tok, r) for r in rows) if len(e["input_ids"]) <= MAX_TOKENS]
    skipped = len(rows) - len(examples)
    if replay:
        from .replay import examples as chat_examples
        examples += chat_examples(tok, replay, seed)
    trainer = AnswerTrainer(model=model, args=args, train_dataset=examples,
                            data_collator=Collator(tok.pad_token_id), callbacks=[StopOnNaN()])
    resume = any(out.glob("checkpoint-*"))
    start = time.time()
    trainer.train(resume_from_checkpoint=resume or None)
    seconds = time.time() - start
    model.save_pretrained(out / "adapter")
    peak = torch.mps.driver_allocated_memory() if device == "mps" else (
        torch.cuda.max_memory_allocated() if device == "cuda" else 0)
    info = {"name": name, "base": BASE_MODEL, "base_revision": BASE_REVISION, "n": len(rows), "skipped_long": skipped, "replay": replay, "rank": rank, "targets": targets,
            "alpha": 2 * rank, "seed": seed, "epochs": epochs, "lr": lr, "batch_size": batch_size, "micro_batch": micro_batch,
            "label_noise": shuffle_labels, "data_hash": data.data_hash(rows), "steps": trainer.state.global_step,
            "trainable_params": trainable, "seconds": round(seconds, 1), "resumed": resume,
            "device": device, "gpu_memory_gb": round(peak / 1e9, 2),
            "loss": [[h["step"], round(h["loss"], 4)] for h in trainer.state.log_history if "loss" in h]}
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    if max_steps < 0:                          # a copy that is committed; runs/ is not
        log = ROOT / "results" / "runs" / f"{name}.json"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(info) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "loss"}))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--n", type=int, required=True, help="training rows, half per language")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=8, help="rows held in memory at once")
    p.add_argument("--targets", choices=list(TARGETS), default="qv", help="which projections get an adapter")
    p.add_argument("--replay", type=int, default=0, help="ordinary chat rows mixed in, to protect general ability")
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--shuffle-labels", type=float, default=0.0)
    train(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
