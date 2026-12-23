"""Break the first of two fake backends in several ways and compare two proxies."""

from __future__ import annotations

import asyncio
import logging

from fakes import FakeBackend, ask, serve, simple_proxy
from gateway import Backend, Gateway, Settings

SETTINGS = Settings(first_token_timeout=0.4, idle_timeout=0.4, breaker_cool_off=5)
FAULTS = {
    "503": "returns 503",
    "hang": "accepts, never answers",
    "early-error": "error before any text",
    "cut": "connection lost after 3 words",
    "short": "stops cleanly after 3 words",
    "stall": "goes silent after 3 words",
}


def describe(result: dict) -> str:
    if result["done"]:
        return f"full answer ({result['words']} words)"
    words = f"{result['words']} words, " if result["words"] else ""
    return words + (result["error"] or "NO ERROR SHOWN")


async def main() -> None:
    logging.disable()
    for fault, label in FAULTS.items():
        bad, good = FakeBackend(fault), FakeBackend()
        async with serve(bad.app()) as bad_url, serve(good.app()) as good_url:
            gateway = Gateway([Backend(bad_url), Backend(good_url)], SETTINGS)
            async with serve(simple_proxy(bad_url)) as a, serve(gateway.app()) as b:
                before, after = await ask(a, give_up=2), await ask(b, give_up=2)
        print(f"first backend: {label}")
        print(f"  simple proxy  {describe(before)}")
        print(f"  gateway       {describe(after)}")

    print("\n100 requests while every backend returns 503")
    backends = [FakeBackend("503") for _ in range(2)]
    async with serve(backends[0].app()) as u0, serve(backends[1].app()) as u1:
        async with serve(simple_proxy(u0)) as url:
            for _ in range(100):
                await ask(url)
        print(f"  simple proxy  {backends[0].requests} requests reached the backend")
        backends[0].requests = 0
        gateway = Gateway([Backend(u0), Backend(u1)], SETTINGS)
        async with serve(gateway.app()) as url:
            for _ in range(100):
                await ask(url)
        total = sum(b.requests for b in backends)
        print(f"  gateway       {total} requests reached the two backends")


if __name__ == "__main__":
    asyncio.run(main())
