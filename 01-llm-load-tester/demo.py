"""Test one overloaded fake server in three ways and compare what each test reports."""

from __future__ import annotations

import asyncio

import loadtest
from fake_server import FakeServer

BODY = {"model": "fake", "messages": [{"role": "user", "content": "hi"}], "stream": True}
RATE, REQUESTS = 12, 100
RUNS = {
    "closed loop, 4 workers": {"concurrency": 4},
    "open loop, 4 connections": {"rate": RATE, "max_connections": 4},
    "open loop, no cap": {"rate": RATE},
}


async def main() -> None:
    capacity = FakeServer().capacity
    print(f"Fake server: 4 slots, about {capacity:.1f} requests per second at most.")
    print(f"Users send {RATE} per second. Target: first token within 500 ms.\n")
    print("                           p95 TTFT, ms                    finished    met")
    print("test                       from send    from schedule       per second  target")
    for name, load in RUNS.items():
        async with FakeServer() as server:
            results = await loadtest.run(server.url, BODY, requests=REQUESTS, seed=1, **load)
        stats = loadtest.report(results, ttft_target=500, tpot_target=50)
        print(
            f"{name:<26} {stats['ttft_from_send_ms']['p95']:>9.0f}"
            f"{stats['ttft_ms']['p95']:>17.0f}{stats['requests_per_second']:>17}"
            f"{stats['met_target_percent']:>7.0f}%"
        )


if __name__ == "__main__":
    asyncio.run(main())
