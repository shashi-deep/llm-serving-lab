"""Check the load tester against a simulator whose delays are known (used in CI).

Expects llm-d-inference-sim with --time-to-first-token 200ms --inter-token-latency 20ms
--max-num-seqs 4. The simulator runs no model.
"""

from __future__ import annotations

import asyncio
import sys

import loadtest

TOKENS = 21
BODY = {
    "model": "sim",
    "messages": [{"role": "user", "content": "hello"}],
    "max_tokens": TOKENS,
    "ignore_eos": True,
    "stream": True,
    "stream_options": {"include_usage": True},
}
CAPACITY = 4 / (0.200 + 0.020 * (TOKENS - 1))  # four slots, 0.6 s per request


async def main(url: str) -> int:
    runs = {
        "light load, 2 per second": {"rate": 2, "requests": 20},
        "closed loop, 4 workers": {"concurrency": 4, "requests": 80},
        "open loop, 12 per second": {"rate": 12, "requests": 80},
    }
    print(f"Simulator: 200 ms to first token, 20 ms per token, {CAPACITY:.1f} requests/s at most")
    print(f"{'run':<26}{'TTFT p50':>10}{'TTFT p95':>10}{'TPOT p50':>10}{'req/s':>8}")
    seen = {}
    for name, load in runs.items():
        stats = loadtest.report(await loadtest.run(url, BODY, seed=1, **load), 500, 50)
        if stats["failed"]:
            print(f"{name}: {stats['failed']} failed, {stats['errors']}")
            return 1
        seen[name] = stats
        print(
            f"{name:<26}{stats['ttft_ms']['p50']:>10}{stats['ttft_ms']['p95']:>10}"
            f"{stats['tpot_ms']['p50']:>10}{stats['requests_per_second']:>8}"
        )
    light, closed, opened = seen.values()
    checks = {
        "TTFT is the configured 200 ms": 200 <= light["ttft_ms"]["p50"] <= 230,
        "TPOT is the configured 20 ms": 19 <= light["tpot_ms"]["p50"] <= 24,
        "closed loop hides the queue": closed["ttft_ms"]["p95"] <= 260,
        "open loop shows it": opened["ttft_ms"]["p95"] >= 1500,
    }
    for name, passed in checks.items():
        print(f"{'ok  ' if passed else 'FAIL'} {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1")))
