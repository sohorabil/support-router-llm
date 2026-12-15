"""Level 4, step 4: sort a model's mistakes into wrong label / invented label / chatter.

Run:  .venv/bin/python level4_errors.py data/preds_model1_n291_b16.jsonl
"""

import random
import re
import sys
from collections import Counter

import task
from labels import LABELS

path = sys.argv[1] if len(sys.argv) > 1 else "data/preds_model1_n291_b16.jsonl"
rows = task.read_jsonl(path)
wrong = [r for r in rows if r["pred"] != r["gold"]]


def kind(r):
    reply = r["reply"].strip()
    if r["pred"] is not None:
        return "wrong label"            # a real label, but not the right one
    if re.fullmatch(r"[a-z_]+", reply):
        return "invented label"         # looks like a label, but isn't one of the 27
    return "chatter"                    # words or sentences instead of a label


kinds = Counter(kind(r) for r in wrong)
print(f"{path}: {len(rows)} questions, {len(wrong)} wrong\n")
print("KINDS OF MISTAKE")
for k, n in kinds.most_common():
    print(f"  {k:15} {n:4}  ({n / len(wrong):.0%} of mistakes)")

print("\nMOST COMMON WRONG ANSWERS (gold → what it said)")
for (g, p), n in Counter((r["gold"], r["pred"] or r["reply"].strip()) for r in wrong).most_common(8):
    print(f"  {n:3}×  {g:26} → {p}")

print("\nINVENTED LABELS IT USED")
print("  ", Counter(r["reply"].strip() for r in wrong if kind(r) == "invented label").most_common(10))

print("\nACCURACY PER LABEL (worst first)")
per = {}
for label in LABELS:
    group = [r for r in rows if r["gold"] == label]
    per[label] = (sum(r["pred"] == label for r in group), len(group))
for label, (ok, n) in sorted(per.items(), key=lambda x: x[1][0] / x[1][1])[:8]:
    print(f"  {label:26} {ok:2}/{n:2}  {ok / n:.0%}")
never = [l for l in LABELS if not any(r["pred"] == l for r in rows)]
print(f"\nLABELS IT NEVER ANSWERED: {len(never)} {never}")

print("\n10 RANDOM MISTAKES TO READ")
random.seed(3)
for r in random.sample(wrong, 10):
    print(f"  [{kind(r):14}] gold={r['gold']:24} said={r['reply'].strip()[:28]!r:30} | {r['text'][:50]}")
