"""Cost calculator for the course. Every lab prints a prediction from here
before it spends money, and the real figure after.

    python labs/costs.py prices
    python labs/costs.py run --gpu T4 --seconds 300
    python labs/costs.py tokens --gpu L4 --tokens-per-sec 1500 --utilisation 0.3
    python labs/costs.py breakeven --gpu L4 --tokens-per-sec 1500 --api-per-1m 0.20
    python labs/costs.py monthly --gpu T4 --requests-per-day 5000 --seconds-per-request 0.4

Prices come from prices.json next to this file. They go stale: check the
`verified` date in that file against the provider's pricing page.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

PRICES_FILE = Path(__file__).with_name("prices.json")


def load_prices() -> dict:
    return json.loads(PRICES_FILE.read_text())


def hourly_rate(gpu: str | None, cpu: float = 0.0, memory_gb: float = 0.0) -> float:
    """Dollars per hour for one container. `gpu` None or "cpu" means no GPU."""
    prices = load_prices()["modal"]
    rate = cpu * prices["cpu_core_per_hour"] + memory_gb * prices["memory_gib_per_hour"]
    if gpu and gpu.lower() != "cpu":
        table = {k.lower(): v for k, v in prices["gpu_per_hour"].items()}
        if gpu.lower() not in table:
            raise KeyError(f"no price for GPU {gpu!r}; known: {sorted(prices['gpu_per_hour'])}")
        rate += table[gpu.lower()]
    return rate


def run_cost(gpu: str | None, seconds: float, cpu: float = 0.0, memory_gb: float = 0.0) -> float:
    return hourly_rate(gpu, cpu, memory_gb) * seconds / 3600


def cost_per_million_tokens(rate_per_hour: float, tokens_per_sec: float, utilisation: float) -> float:
    """Self-hosted price per 1M tokens.

    `utilisation` is the share of billed time spent doing useful work. A GPU
    that is up all day but busy 10% of the time has utilisation 0.1 and costs
    ten times more per token than its benchmark suggests.
    """
    if not 0 < utilisation <= 1:
        raise ValueError("utilisation must be in (0, 1]")
    if tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec must be positive")
    return rate_per_hour / (tokens_per_sec * utilisation * 3600) * 1_000_000


def breakeven_utilisation(rate_per_hour: float, tokens_per_sec: float, api_per_1m: float) -> float:
    """Utilisation above which self-hosting beats the API. >1 means never."""
    return rate_per_hour / (tokens_per_sec * 3600) * 1_000_000 / api_per_1m


def monthly_scale_to_zero(
    rate_per_hour: float,
    requests_per_day: float,
    seconds_per_request: float,
    idle_window: float,
    cold_start_seconds: float,
) -> dict:
    """Estimate a month of one scale-to-zero container with evenly random traffic.

    Requests are modelled as a Poisson process. The container stays up for
    `idle_window` seconds after each request, so it is down only when the gap
    between requests exceeds that window. Real traffic is burstier than this
    (quiet nights, busy days), which makes scale-to-zero cheaper than shown.
    """
    lam = requests_per_day / 86400
    p_cold = math.exp(-lam * idle_window)
    cold_per_day = requests_per_day * p_cold
    up_fraction = min(1.0, 1 - math.exp(-lam * (idle_window + seconds_per_request))
                      + cold_per_day * cold_start_seconds / 86400)
    hours = up_fraction * 24 * 30
    return {
        "up_fraction": round(up_fraction, 4),
        "cold_starts_per_day": round(cold_per_day, 1),
        "cold_start_share": round(p_cold, 4),
        "billed_hours": round(hours, 1),
        "dollars": round(hours * rate_per_hour, 2),
    }


def monthly_always_on(rate_per_hour: float) -> dict:
    return {"billed_hours": 720.0, "dollars": round(720 * rate_per_hour, 2)}


def fmt(dollars: float) -> str:
    return f"${dollars:,.4f}" if dollars < 1 else f"${dollars:,.2f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prices", help="print the price table")

    def hw(sp):
        sp.add_argument("--gpu", default="cpu", help='GPU name from prices.json, or "cpu"')
        sp.add_argument("--cpu", type=float, default=0.0, help="CPU cores to add to the bill")
        sp.add_argument("--memory-gb", type=float, default=0.0)

    r = sub.add_parser("run", help="cost of one job of known length")
    hw(r)
    r.add_argument("--seconds", type=float, required=True)

    t = sub.add_parser("tokens", help="self-hosted $ per 1M tokens")
    hw(t)
    t.add_argument("--tokens-per-sec", type=float, required=True)
    t.add_argument("--utilisation", type=float, default=1.0)

    b = sub.add_parser("breakeven", help="when does self-hosting beat an API")
    hw(b)
    b.add_argument("--tokens-per-sec", type=float, required=True)
    b.add_argument("--api-per-1m", type=float, required=True, help="API $ per 1M tokens")

    m = sub.add_parser("monthly", help="scale-to-zero versus always-on for a month")
    hw(m)
    m.add_argument("--requests-per-day", type=float, required=True)
    m.add_argument("--seconds-per-request", type=float, required=True)
    m.add_argument("--idle-window", type=float, default=60)
    m.add_argument("--cold-start-seconds", type=float, default=30)

    a = p.parse_args()
    if a.cmd == "prices":
        print(json.dumps(load_prices(), indent=2))
        return

    rate = hourly_rate(a.gpu, a.cpu, a.memory_gb)
    print(f"hardware: {a.gpu}  ->  {fmt(rate)}/hour")
    if a.cmd == "run":
        print(f"{a.seconds:.0f} s  ->  {fmt(run_cost(a.gpu, a.seconds, a.cpu, a.memory_gb))}")
    elif a.cmd == "tokens":
        c = cost_per_million_tokens(rate, a.tokens_per_sec, a.utilisation)
        print(f"{a.tokens_per_sec:.0f} tok/s at {a.utilisation:.0%} utilisation  ->  {fmt(c)} per 1M tokens")
    elif a.cmd == "breakeven":
        u = breakeven_utilisation(rate, a.tokens_per_sec, a.api_per_1m)
        full = cost_per_million_tokens(rate, a.tokens_per_sec, 1.0)
        print(f"self-hosted at 100% utilisation: {fmt(full)} per 1M tokens; API: {fmt(a.api_per_1m)}")
        if u > 1:
            print("the API is cheaper at any load on this hardware")
        else:
            print(f"self-hosting is cheaper once the GPU is busy more than {u:.1%} of billed time")
    elif a.cmd == "monthly":
        z = monthly_scale_to_zero(rate, a.requests_per_day, a.seconds_per_request,
                                  a.idle_window, a.cold_start_seconds)
        on = monthly_always_on(rate)
        print(f"scale to zero ({a.idle_window:.0f} s window): {fmt(z['dollars'])}/month, "
              f"{z['billed_hours']} billed hours, {z['cold_start_share']:.1%} of requests hit a cold start")
        print(f"always on: {fmt(on['dollars'])}/month, no cold starts")


if __name__ == "__main__":
    main()
