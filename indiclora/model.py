"""Load the model and classify by constrained decoding.

At every step the model may only pick tokens that continue one of the 60 labels. So every system,
the untuned one included, always answers with a valid label: a baseline can't lose marks for format.
"""
import torch

from . import BASE_MODEL, BASE_REVISION

CACHE = "past_key_values"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def pick_dtype(device):
    """bfloat16 where the chip has it, else float32. Not float16: on a T4, two of three runs turned into NaN."""
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float32
    return torch.float32 if device == "cpu" else torch.bfloat16


def load_tokenizer(name=BASE_MODEL, revision=BASE_REVISION):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.padding_side = "left"
    return tok


def load_model(adapter=None, name=BASE_MODEL, revision=BASE_REVISION, device=None):
    from transformers import AutoModelForCausalLM
    device = device or pick_device()
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=pick_dtype(device))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    return model.to(device).eval()


class LabelTrie:
    """All labels as token paths. A node maps a token to the next node; a finished path ends in `end`."""

    def __init__(self, tok, labels, end="<|im_end|>"):
        self.root, self.leaf = {}, {}
        end_id = tok.convert_tokens_to_ids(end)
        for label in labels:
            node = self.root
            for t in tok.encode(label, add_special_tokens=False) + [end_id]:
                node = node.setdefault(t, {})
            self.leaf[id(node)] = label


def _expand(cache, n):
    """A copy of a one-row prefix cache, repeated for a batch of n."""
    import copy
    c = copy.deepcopy(cache)
    c.batch_repeat_interleave(n)
    return c


@torch.inference_mode()
def label_prior(model, tok, trie, empty_prompts, batch_size=16):
    """How much the model likes each choice when the message says nothing.

    A small untuned model answers with a few favourite labels whatever you ask. Subtracting this prior
    (contextual calibration, Zhao et al. 2021) makes the zero-shot baseline fairer. Returns, for every
    node with more than one way on, the average log-probability of each way.
    """
    todo, stack = [], [(trie.root, [])]
    while stack:
        node, path = stack.pop()
        if len(node) > 1:
            todo.append((node, path))
        stack += [(child, path + [t]) for t, child in node.items()]
    total = {id(node): torch.zeros(len(node)) for node, _ in todo}
    jobs = [(node, tok.encode(p, add_special_tokens=False) + path) for p in empty_prompts for node, path in todo]
    for s in range(0, len(jobs), batch_size):
        part = jobs[s:s + batch_size]
        enc = tok.pad({"input_ids": [ids for _, ids in part]}, return_tensors="pt").to(model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1].float().cpu()
        for row, (node, _) in enumerate(part):
            total[id(node)] += torch.log_softmax(logits[row, list(node)], 0) / len(empty_prompts)
    return total


@torch.inference_mode()
def classify(model, tok, trie, prompts, batch_size=64, prefix="", prior=None):
    """Return (labels, confidences). `prefix` is text shared by all prompts; it is run once and reused."""
    device = next(model.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out, conf = [None] * len(prompts), [0.0] * len(prompts)
    cache0, n0 = None, 0
    if prefix:
        ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        cache0, n0 = model(ids, use_cache=True, logits_to_keep=1).past_key_values, ids.shape[1]
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        enc = tok([prompts[i] for i in batch], return_tensors="pt", padding=True, pad_to_multiple_of=16,
                  add_special_tokens=False).to(device)
        mask = enc.attention_mask
        if n0:
            mask = torch.cat([mask.new_ones(len(batch), n0), mask], 1)
        pos = (mask.cumsum(1) - 1).clamp(min=0)[:, n0:]
        res = model(enc.input_ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1,
                    **({CACHE: _expand(cache0, len(batch))} if n0 else {}))
        nodes, logp, last = [trie.root] * len(batch), [0.0] * len(batch), pos[:, -1:]
        while True:
            logits = res.logits[:, -1].float().cpu()
            step = []
            for row, node in enumerate(nodes):
                if not node:                       # this row already has its label
                    step.append(tok.pad_token_id)
                    continue
                allowed = list(node)
                lp = torch.log_softmax(logits[row, allowed], 0)
                if prior and id(node) in prior:
                    lp = torch.log_softmax(lp - prior[id(node)], 0)
                best = int(lp.argmax())
                logp[row] += float(lp[best])
                step.append(allowed[best])
                nodes[row] = node[allowed[best]]
            if not any(nodes):
                break
            last = last + 1
            mask = torch.cat([mask, mask.new_ones(len(batch), 1)], 1)
            res = model(torch.tensor(step, device=device)[:, None], attention_mask=mask, position_ids=last,
                        **{CACHE: res.past_key_values}, use_cache=True, logits_to_keep=1)
        res = None
        if device.type == "mps":
            torch.mps.empty_cache()                # buffers of old shapes pile up otherwise
        for row, i in enumerate(batch):
            out[i], conf[i] = trie.leaf[id(nodes[row])], float(torch.tensor(logp[row]).exp())
    return out, conf
