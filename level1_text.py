"""Level 1, step 2: one support message through a hosted text model on Runware.

Run:  .venv/bin/python level1_text.py
"""

import os
import time
from pathlib import Path

from openai import OpenAI

import task

# --- 1. Load the key from .env without printing it -------------------------
for line in Path(".env").read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip())

# --- 2. The labels (expected Bitext intents; confirmed in Level 3) ---------
from labels import LABELS

MODEL = "deepseek-v4-flash"

# --- 3. A client pointed at Runware instead of OpenAI ----------------------
client = OpenAI(base_url="https://api.runware.ai/v1", api_key=os.environ["RUNWARE_API_KEY"])


# Settings some models refuse (e.g. newer Claude models reject `temperature`).
# Filled in automatically the first time a model returns a 400 for one of them.
REJECTED: dict[str, set[str]] = {}
OPTIONAL = {"temperature": 0, "reasoning_effort": "none"}  # same answers; no hidden thinking


def classify(text: str, model: str = MODEL, max_tokens: int = 12) -> dict:
    """Send one message, return the label, raw reply, tokens, cost and seconds."""
    from openai import BadRequestError

    while True:
        extra = {k: v for k, v in OPTIONAL.items() if k not in REJECTED.get(model, set())}
        start = time.perf_counter()
        try:
            reply = client.chat.completions.create(
                model=model,
                messages=task.build_messages(text, LABELS),
                max_tokens=max_tokens,
                **extra,
            )
            break
        except BadRequestError as e:
            bad = [k for k in extra if k in str(e)]
            if not bad:
                raise
            REJECTED.setdefault(model, set()).update(bad)  # drop it and retry
    seconds = time.perf_counter() - start
    raw = reply.choices[0].message.content or ""
    usage = reply.usage
    extra = reply.model_extra or {}
    return {
        "label": task.parse_label(raw, LABELS),
        "raw": raw,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "cost": extra.get("cost") or (usage.model_extra or {}).get("cost") if usage else extra.get("cost"),
        "seconds": round(seconds, 2),
        "usage_raw": usage.model_dump() if usage else None,
    }


if __name__ == "__main__":
    result = classify("I want my money back for the shoes I returned last week")
    for key, value in result.items():
        print(f"{key:18} {value}")
