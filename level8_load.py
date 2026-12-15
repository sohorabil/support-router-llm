"""Level 8: load-test our Model 2 endpoint with 1, 4, 16 and 64 users at once.

Run:  .venv/bin/python level8_load.py
"""

import asyncio
import statistics
import time

from openai import AsyncOpenAI

import task
from labels import LABELS
from level8_client import URL, classify  # classify() also loads the login from .env
import os

T4_PER_HOUR = 0.59
LEVELS = [64, 128, 256]          # how many users at the same time (first sweep was 1, 4, 16, 64)
REQUESTS_PER_LEVEL = 256         # at least one request per user at 256 users (first sweep: 192)

rows = task.read_jsonl("data/test.jsonl")
client = AsyncOpenAI(base_url=f"{URL}/v1",
                     api_key=f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}",
                     max_retries=0, timeout=60)


async def one(row, results):
    """One simulated customer message: record how long it took and whether it was right."""
    s = time.perf_counter()
    try:
        r = await client.chat.completions.create(
            model="model2", messages=task.build_messages(row["text"], LABELS),
            max_tokens=12, temperature=0)
        pred = task.parse_label(r.choices[0].message.content or "", LABELS)
        results.append((time.perf_counter() - s, pred == row["label"], None))
    except Exception as e:  # noqa: BLE001
        results.append((time.perf_counter() - s, False, type(e).__name__))


async def run_level(users: int):
    """`users` workers share a queue of messages; each sends its next one as soon as it gets an answer."""
    queue = asyncio.Queue()
    for i in range(REQUESTS_PER_LEVEL):
        queue.put_nowait(rows[i % len(rows)])
    results = []

    async def worker():
        while not queue.empty():
            await one(queue.get_nowait(), results)

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(users)))
    wall = time.perf_counter() - start

    lat = sorted(r[0] for r in results if r[2] is None)
    errors = [r[2] for r in results if r[2]]
    p50 = statistics.median(lat)
    p95 = lat[int(0.95 * (len(lat) - 1))]
    rps = len(lat) / wall
    per_1000 = T4_PER_HOUR / 3600 / rps * 1000  # if the GPU is kept this busy all the time
    correct = sum(r[1] for r in results) / len(results)
    return users, p50, p95, rps, per_1000, len(errors), correct


async def main():
    print("waking the server (may take minutes on a cold start)...")
    w = classify("I want my money back for the shoes I returned last week")
    print(f"server ready after {w['seconds']} s  (answer: {w['raw']})\n")

    print(f"{'users':>5} {'p50 s':>7} {'p95 s':>7} {'req/s':>7} {'$/1,000':>9} {'errors':>6} {'correct':>8}")
    for users in LEVELS:
        u, p50, p95, rps, c, err, ok = await run_level(users)
        print(f"{u:5} {p50:7.3f} {p95:7.3f} {rps:7.1f} {c:9.5f} {err:6} {ok:8.1%}")


if __name__ == "__main__":
    asyncio.run(main())
