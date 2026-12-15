"""Shared, dependency-free logic for the course task: intent classification.

Every lab imports this file, so the prompt, the answer parser and the metric
are identical for the base model, the fine-tuned model, the teacher, the
distilled student and the CPU build. If they differed, the comparison table
at the end of the course would be meaningless.

Nothing here needs a GPU or a network, so it is unit-tested in
tests/test_task.py.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

SYSTEM_PROMPT = (
    "You are a support-ticket router. Read the customer message and reply "
    "with exactly one label from the list. Reply with the label only."
)


def build_messages(text: str, labels: list[str], answer: str | None = None) -> list[dict]:
    """Chat messages for one example. With `answer`, it is a training example."""
    user = "Labels: " + ", ".join(labels) + "\n\nCustomer message: " + text.strip()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


def parse_label(output: str, labels: list[str]) -> str | None:
    """Map raw model output to one of `labels`, or None if it names none.

    Small models add punctuation, quotes or a sentence around the label, so an
    exact string match under-reports accuracy. Longest label first, so that
    "cancel_order" is not mistaken for a shorter label it contains.
    """
    norm = re.sub(r"[^a-z0-9_ ]", " ", output.lower()).replace(" ", "_")
    norm = re.sub(r"_+", "_", norm).strip("_")
    if norm in labels:
        return norm
    for label in sorted(labels, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])", norm):
            return label
    return None


def accuracy(predictions: list[str | None], gold: list[str]) -> dict:
    if len(predictions) != len(gold):
        raise ValueError("predictions and gold differ in length")
    correct = sum(p == g for p, g in zip(predictions, gold))
    unparsed = sum(p is None for p in predictions)
    n = len(gold)
    return {
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "unparsed": unparsed,
    }


def clean_rows(rows: list[dict], text_key: str, label_key: str) -> list[dict]:
    """Normalise to {"text", "label"}, drop empties and exact duplicate texts."""
    seen: set[str] = set()
    out = []
    for row in rows:
        text = " ".join(str(row.get(text_key) or "").split())
        label = str(row.get(label_key) or "").strip().lower().replace(" ", "_")
        if not text or not label:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"text": text, "label": label})
    return out


def stratified_split(
    rows: list[dict], n_train: int, n_val: int, n_test: int, seed: int = 0
) -> dict[str, list[dict]]:
    """Split so every label appears in every split in the same proportion.

    Rows are deduplicated before this is called, so no text can sit in both
    train and test. That leak is the most common way an evaluation lies.
    """
    total = n_train + n_val + n_test
    if total > len(rows):
        raise ValueError(f"asked for {total} rows, only {len(rows)} available")
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    sizes = {"train": n_train, "val": n_val, "test": n_test}
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        start = 0
        for name, size in sizes.items():
            take = round(len(group) * size / len(rows))
            splits[name].extend(group[start : start + take])
            start += take
    for name in splits:
        rng.shuffle(splits[name])
    return splits


def label_counts(rows: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(r["label"] for r in rows).items()))


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
