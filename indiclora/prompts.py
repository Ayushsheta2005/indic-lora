"""Prompts. The base model gets the full label list in every prompt; the fine-tuned model has learnt it."""

# Short on purpose: it is repeated in every training row. It still marks the task, so that ordinary chat
# (no such system line) is pushed around less by the adapter.
SYSTEM = "Classify the intent."

# The three zero-shot prompts tried on dev. The best one there is the one used on test.
ZERO_SHOT = {
    "plain": "Classify the user's message to a voice assistant into exactly one intent.\n"
             "Intents: {labels}\nReply with the intent label only.",
    "indic": "You are the intent classifier of a voice assistant. The user writes in Hindi or Telugu, sometimes "
             "mixed with English. Work out what the user wants, then pick the one intent that fits best.\n"
             "Intents, one per line:\n{lines}\nReply with one label from the list and nothing else.",
    "described": "Classify the user's message to a voice assistant. Labels are written area_action. For example, "
                 "alarm_set means setting an alarm, iot_hue_lightoff means switching a light off, qa_factoid means "
                 "a factual question, and general_quirky means small talk or an odd request.\n"
                 "Labels: {labels}\nReply with the label only.",
}


def system_with_labels(name, labels):
    return ZERO_SHOT[name].format(labels=", ".join(labels), lines="\n".join(labels))


def chat(system, shots, text):
    """Qwen chat format, with thinking switched off the way the model's own template does it."""
    out = f"<|im_start|>system\n{system}<|im_end|>\n"
    for s in shots:
        out += f"<|im_start|>user\n{s['text']}<|im_end|>\n<|im_start|>assistant\n{s['intent']}<|im_end|>\n"
    return out + f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
