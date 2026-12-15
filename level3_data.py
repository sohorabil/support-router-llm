"""Level 3, step 2: download the Bitext dataset, clean it, split it, save it.

Runs on your Mac (no GPU needed).
Run:  .venv/bin/python level3_data.py
Writes: data/train.jsonl, data/val.jsonl, data/test.jsonl, data/labels.json
"""

import json
import re
from pathlib import Path

from datasets import load_dataset

import task
from level3_checks import LONG_NUMBER, near_key

DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
OUT = Path("data")

# 1. Download all rows (Hugging Face caches it, so a second run is instant).
raw = load_dataset(DATASET, split="train")
print(f"downloaded:      {len(raw):,} rows, columns {raw.column_names}")

# 2. Privacy habit: replace raw order/account numbers with the dataset's placeholder.
raw_rows = list(raw)
masked = 0
for r in raw_rows:
    new = re.sub(LONG_NUMBER, "{{Order Number}} ", r["instruction"])
    masked += new != r["instruction"]
    r["instruction"] = new
print(f"masked numbers:  {masked} rows had a 6+ digit number replaced")

# 3. Clean: keep only text + label, tidy spaces, drop empty and exact-duplicate texts.
rows = task.clean_rows(raw_rows, text_key="instruction", label_key="intent")
print(f"after cleaning:  {len(rows):,} rows ({len(raw) - len(rows):,} removed)")

# 4. Split: 2,000 / 300 / 300, every label in the same proportion in each pile.
splits = task.stratified_split(rows, n_train=2000, n_val=300, n_test=300, seed=0)

# 5. Honest exam: drop val/test messages that are near-copies of a training message.
train_keys = {near_key(r["text"]) for r in splits["train"]}
for name in ("val", "test"):
    before = len(splits[name])
    splits[name] = [r for r in splits[name] if near_key(r["text"]) not in train_keys]
    print(f"near-copies:     removed {before - len(splits[name])} from {name}")

# 6. Save each pile as JSONL (one JSON object per line) and the label list.
OUT.mkdir(exist_ok=True)
for name, part in splits.items():
    task.write_jsonl(str(OUT / f"{name}.jsonl"), part)
    print(f"saved {name:5}:     {len(part):,} rows -> data/{name}.jsonl")

labels = sorted({r["label"] for r in rows})
(OUT / "labels.json").write_text(json.dumps(labels, indent=2))
print(f"saved labels:    {len(labels)} labels -> data/labels.json")
