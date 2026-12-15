"""Level 3, step 3: prove the data is fit to train and test on.

Run:  .venv/bin/python level3_checks.py
"""

import json
import re
from collections import Counter

import task

FILLER = {"i", "a", "the", "my", "to", "me", "can", "you", "please"}
LONG_NUMBER = r"\d{6,}"


def near_key(text: str) -> str:
    """Looser match: drop {{placeholders}}, digits, punctuation and filler words.

    Two messages with the same near_key differ only by a word like "my"/"the",
    so one in train and one in test is a leak.
    """
    t = re.sub(r"\{\{.*?\}\}", " ", text.lower())
    t = re.sub(r"[^a-z ]", " ", t)
    return " ".join(w for w in t.split() if w not in FILLER)


def main():
    splits = {name: task.read_jsonl(f"data/{name}.jsonl") for name in ("train", "val", "test")}
    labels = json.loads(open("data/labels.json").read())

    # --- Check 1: every label in every pile, in similar proportion ---------
    print("CHECK 1 · label counts per pile")
    counts = {name: task.label_counts(rows) for name, rows in splits.items()}
    print(f"  {'label':26} {'train':>6} {'val':>5} {'test':>5}")
    for label in labels:
        print(f"  {label:26} {counts['train'].get(label, 0):6} "
              f"{counts['val'].get(label, 0):5} {counts['test'].get(label, 0):5}")
    missing = [(n, l) for n in splits for l in labels if counts[n].get(l, 0) == 0]
    print(f"  labels missing from a pile: {len(missing)} {missing if missing else ''}")

    # --- Check 2: no message in more than one pile -------------------------
    print("\nCHECK 2 · overlap between piles")
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        exact = {r["text"].lower() for r in splits[a]} & {r["text"].lower() for r in splits[b]}
        near = {near_key(r["text"]) for r in splits[a]} & {near_key(r["text"]) for r in splits[b]}
        print(f"  {a:5} ∩ {b:5}: exact {len(exact)}   near-duplicates {len(near)}")

    # --- Check 3: personal data in the text --------------------------------
    print("\nCHECK 3 · personal data scan (all piles)")
    patterns = {
        "email address": r"[\w.+-]+@[\w-]+\.[\w.]+",
        "phone number": r"\+?\d[\d\s().-]{7,}\d",
        "long number (card/order/account)": LONG_NUMBER,
        "web link": r"https?://\S+|www\.\S+",
    }
    all_rows = [r for rows in splits.values() for r in rows]
    for name, pat in patterns.items():
        hits = [r["text"] for r in all_rows if re.search(pat, r["text"])]
        print(f"  {name:34} {len(hits):4}  {hits[:2] if hits else ''}")
    placeholders = Counter(m for r in all_rows for m in re.findall(r"\{\{.*?\}\}", r["text"]))
    print(f"  placeholders instead of real data: {sum(placeholders.values())} uses, "
          f"e.g. {placeholders.most_common(5)}")


if __name__ == "__main__":
    main()
