"""Level 8: talk to OUR Model 2 endpoint exactly like we talked to Runware in Level 1.

Run:  .venv/bin/python level8_client.py
"""

import os
import time
from pathlib import Path

from openai import APIStatusError, OpenAI

import task
from labels import LABELS

URL = "https://sohorabil--fde-level8-server.us-east.modal.direct"

for line in Path(".env").read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

# The ONLY differences from Level 1: the address and the key.
client = OpenAI(
    base_url=f"{URL}/v1",
    api_key=f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}",
)


def classify(text: str, wait_for_start: float = 900) -> dict:
    """One request. While the server is still starting (503), wait and try again."""
    start = time.perf_counter()
    while True:
        try:
            r = client.chat.completions.create(
                model="model2", messages=task.build_messages(text, LABELS),
                max_tokens=12, temperature=0)
            break
        except APIStatusError as e:
            if e.status_code == 503 and time.perf_counter() - start < wait_for_start:
                time.sleep(5)
                continue
            raise
    raw = r.choices[0].message.content or ""
    return {"label": task.parse_label(raw, LABELS), "raw": raw,
            "prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens,
            "seconds": round(time.perf_counter() - start, 2)}


if __name__ == "__main__":
    first = classify("I want my money back for the shoes I returned last week")
    print("call 1 (cold start):", first)
    second = classify("Where is my package? It was supposed to arrive yesterday")
    print("call 2 (warm):      ", second)
