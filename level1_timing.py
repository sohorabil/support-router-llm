"""Level 1, step 4: time 10 requests and report the median latency and cost.

Run:  .venv/bin/python level1_timing.py
"""

import statistics

from level1_text import classify

# Price per 1M tokens for deepseek-v4-flash (Runware /v1/models, 2026-11-27)
PRICE_IN, PRICE_OUT = 0.076, 0.153

# 10 messages with the label we expect (our own guess, not official data)
MESSAGES = [
    ("Where is my package? It was supposed to arrive yesterday", "track_order"),
    ("I need to cancel the order I placed this morning", "cancel_order"),
    ("I forgot my password and can't log in", "recover_password"),
    ("When will I get the refund for my returned jacket?", "track_refund"),
    ("Can I pay with PayPal?", "check_payment_methods"),
    ("Please send me the invoice for order 4471", "get_invoice"),
    ("I want to talk to a real person", "contact_human_agent"),
    ("How do I delete my account?", "delete_account"),
    ("I moved, please update my delivery address", "change_shipping_address"),
    ("Your service is terrible, nobody answers my emails", "complaint"),
]

rows = []
for text, expected in MESSAGES:
    r = classify(text)
    cost = (r["prompt_tokens"] * PRICE_IN + r["completion_tokens"] * PRICE_OUT) / 1_000_000
    ok = "✓" if r["label"] == expected else "✗"
    rows.append((r["seconds"], cost))
    print(f"{r['seconds']:5.2f}s  {ok}  got={r['label']!s:24} expected={expected:24} {text[:40]}")

times = [s for s, _ in rows]
costs = [c for _, c in rows]
print()
print(f"median latency: {statistics.median(times):.2f}s   min {min(times):.2f}s   max {max(times):.2f}s")
print(f"mean latency:   {statistics.mean(times):.2f}s")
print(f"total cost:     ${sum(costs):.6f}   per request ${statistics.mean(costs):.7f}")
print(f"per 1,000:      ${statistics.mean(costs) * 1000:.4f}")
