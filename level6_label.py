"""Level 6, step 3: the big model labels the 2,000 training messages (we hide the human labels).

Run:  .venv/bin/python level6_label.py
Writes: data/train_bigmodel.jsonl  ({"text", "label"} with the BIG MODEL's labels)
"""

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import task
from level1_text import classify

BIG_MODEL = "anthropic-claude-sonnet-5-5"
PRICE_IN, PRICE_OUT = 2.00, 10.00  # $ per 1M tokens (Runware, 2026-11-28)

rows = task.read_jsonl("data/train.jsonl")
texts = [r["text"] for r in rows]  # ONLY the text goes to the big model; human labels stay hidden


def ask(text, max_tokens):
    for attempt in range(3):
        try:
            return classify(text, model=BIG_MODEL, max_tokens=max_tokens)
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return {"label": None, "raw": f"ERROR: {e}", "prompt_tokens": 0, "completion_tokens": 0}
            time.sleep(2 ** attempt)


def cost(results):
    return sum(r["prompt_tokens"] * PRICE_IN + r["completion_tokens"] * PRICE_OUT for r in results) / 1e6


start = time.perf_counter()
# Pass 1: everyone, short answers.
with ThreadPoolExecutor(max_workers=8) as pool:
    results = list(pool.map(lambda t: ask(t, 12), texts))
cost1 = cost(results)
empty = [i for i, r in enumerate(results) if r["label"] is None]
print(f"pass 1: {len(texts)} labelled, {len(empty)} empty/unparsed, cost ${cost1:.3f}")

# Pass 2: only the empty ones, with room to think.
with ThreadPoolExecutor(max_workers=8) as pool:
    retry = list(pool.map(lambda i: ask(texts[i], 256), empty))
for i, r in zip(empty, retry):
    results[i] = r
cost2 = cost(retry)
still = [i for i, r in enumerate(results) if r["label"] is None]
print(f"pass 2: {len(empty)} re-asked, {len(empty) - len(still)} fixed, {len(still)} still unparsed, cost ${cost2:.3f}")

# Keep only rows the big model labelled; save with ITS labels.
labelled = [{"text": t, "label": r["label"]} for t, r in zip(texts, results) if r["label"] is not None]
task.write_jsonl("data/train_bigmodel.jsonl", labelled)

# Bonus check (analysis only, never used for training): agreement with the hidden human labels.
pairs = [(row["label"], r["label"]) for row, r in zip(rows, results) if r["label"] is not None]
agree = sum(h == b for h, b in pairs)
print(f"\nsaved:      {len(labelled)} rows -> data/train_bigmodel.jsonl (dropped {len(still)})")
print(f"agreement:  {agree}/{len(pairs)} = {agree / len(pairs):.1%} with the hidden human labels")
print(f"total cost: ${cost1 + cost2:.3f}   time {time.perf_counter() - start:.0f} s")
print("\nmost common disagreements (human → big model):")
for (h, b), n in Counter(p for p in pairs if p[0] != p[1]).most_common(8):
    print(f"  {n:3}×  {h:26} → {b}")
