"""Score any Runware text model on the same 291-question test set.

Run:  .venv/bin/python level4_api_eval.py                               # DeepSeek (API model)
      .venv/bin/python level4_api_eval.py anthropic-claude-sonnet-5-5   # big model
"""

import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import task
from level1_text import MODEL as DEFAULT_MODEL, classify

# $ per 1M tokens (input, output), from Runware /v1/models on 2026-11-28
PRICES = {
    "deepseek-v4-flash": (0.076, 0.153),
    "anthropic-claude-sonnet-5-5": (2.00, 10.00),
}
MODEL = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
PRICE_IN, PRICE_OUT = PRICES[MODEL]

rows = task.read_jsonl("data/test.jsonl")


def ask(row):
    """One request, retried up to 3 times if the network or server hiccups."""
    for attempt in range(3):
        try:
            return classify(row["text"], model=MODEL)
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return {"label": None, "raw": f"ERROR: {e}", "prompt_tokens": 0,
                        "completion_tokens": 0, "seconds": 0.0}
            time.sleep(2 ** attempt)


start = time.perf_counter()
with ThreadPoolExecutor(max_workers=8) as pool:  # 8 requests in flight at once
    results = list(pool.map(ask, rows))
wall = time.perf_counter() - start

preds = [r["label"] for r in results]
score = task.accuracy(preds, [r["label"] for r in rows])
cost = sum(r["prompt_tokens"] * PRICE_IN + r["completion_tokens"] * PRICE_OUT for r in results) / 1e6
latencies = [r["seconds"] for r in results if r["seconds"]]
errors = sum(r["raw"].startswith("ERROR") for r in results)

path = "data/preds_api_n291.jsonl" if MODEL == DEFAULT_MODEL else f"data/preds_{MODEL}_n291.jsonl"
task.write_jsonl(path, [
    {"text": row["text"], "gold": row["label"], "reply": r["raw"], "pred": r["label"]}
    for row, r in zip(rows, results)
])

print(f"API model ({MODEL}) · {len(rows)} test rows")
print(f"  accuracy             {score['accuracy']:.1%}  ({round(score['accuracy'] * len(rows))}/{len(rows)})")
print(f"  unparsed             {score['unparsed']}   (request errors: {errors})")
print(f"  latency p50          {statistics.median(latencies):.2f} s per request")
print(f"  wall seconds         {wall:.1f}  (8 in parallel)")
print(f"  total cost           ${cost:.5f}")
print(f"  $ per 1,000 requests ${cost / len(rows) * 1000:.4f}")
print(f"  saved answers        {path}")
