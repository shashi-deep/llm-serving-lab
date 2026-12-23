"""Load test a streaming, OpenAI-compatible chat endpoint.

uv run python loadtest.py --url http://localhost:8000/v1 --model NAME --rate 2 --requests 40
uv run python loadtest.py --url http://localhost:8000/v1 --model NAME --concurrency 4 --requests 40

--rate is open loop: requests arrive on a random schedule fixed in advance, however slow the server
is. --concurrency is closed loop: each worker waits for its answer before it asks again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp


@dataclass
class Result:
    scheduled: float  # when the request was supposed to go out
    sent: float = 0.0
    token_times: list[float] = field(default_factory=list)  # one entry per chunk of text
    usage_tokens: int | None = None
    finished: bool = False  # saw [DONE]
    error: str | None = None
    lines: list[tuple[float, str]] = field(default_factory=list)  # raw stream, for --record

    def feed(self, line: str, at: float) -> None:
        """Handle one line of the event stream."""
        if not line.startswith("data:"):
            return
        data = line[5:].strip()
        if data == "[DONE]":
            self.finished = True
            return
        event = json.loads(data)
        if event.get("error"):
            self.error = f"error event: {event['error']}"
            return
        if event.get("usage"):
            self.usage_tokens = event["usage"].get("completion_tokens")
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            # The first chunk often carries only a role. That is not a token.
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                self.token_times.append(at)

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.token_times)

    @property
    def tokens(self) -> int:
        return self.usage_tokens or len(self.token_times)

    @property
    def ttft(self) -> float:
        """What a user waits: from the moment the request was due, not when it got a connection."""
        return self.token_times[0] - self.scheduled

    @property
    def ttft_from_send(self) -> float:
        return self.token_times[0] - self.sent

    @property
    def tpot(self) -> float:
        """Average time per token after the first."""
        if self.tokens < 2:
            return 0.0
        return (self.token_times[-1] - self.token_times[0]) / (self.tokens - 1)


async def ask(session: aiohttp.ClientSession, url: str, body: dict, result: Result) -> None:
    result.sent = time.perf_counter()
    try:
        async with session.post(f"{url}/chat/completions", json=body) as response:
            if response.status != 200:
                result.error = f"HTTP {response.status}"
                return
            async for raw in response.content:
                at = time.perf_counter()
                line = raw.decode("utf-8").rstrip("\r\n")
                if line:
                    result.lines.append((at, line))
                    result.feed(line, at)
        if not result.finished and result.error is None:
            result.error = "stream ended without [DONE]"
        elif not result.token_times and result.error is None:
            result.error = "no text in the reply"
    except TimeoutError:
        result.error = "timeout"
    except (aiohttp.ClientError, ValueError) as error:
        result.error = type(error).__name__


def arrivals(rate: float, count: int, seed: int) -> list[float]:
    """Poisson arrivals: seconds from the start, decided before the test begins."""
    rng, now, out = random.Random(seed), 0.0, []
    for _ in range(count):
        out.append(now)
        now += rng.expovariate(rate)
    return out


async def open_loop(session, url, body, schedule, max_connections=None) -> list[Result]:
    gate = asyncio.Semaphore(max_connections or len(schedule))
    start = time.perf_counter() + 0.05

    async def one(offset: float) -> Result:
        result = Result(scheduled=start + offset)
        await asyncio.sleep(max(0, result.scheduled - time.perf_counter()))
        async with gate:
            await ask(session, url, body, result)
        return result

    return list(await asyncio.gather(*(one(offset) for offset in schedule)))


async def closed_loop(session, url, body, workers: int, count: int) -> list[Result]:
    results: list[Result] = []

    async def worker() -> None:
        while len(results) < count:
            result = Result(scheduled=time.perf_counter())
            results.append(result)
            await ask(session, url, body, result)

    await asyncio.gather(*(worker() for _ in range(workers)))
    return results


async def run(
    url: str,
    body: dict,
    *,
    requests: int,
    rate: float | None = None,
    concurrency: int | None = None,
    max_connections: int | None = None,
    seed: int = 0,
    timeout: float = 120,
) -> list[Result]:
    # aiohttp allows 100 connections by default and silently queues the rest. limit=0 removes that.
    connector = aiohttp.TCPConnector(limit=0)
    limits = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(connector=connector, timeout=limits) as session:
        if rate:
            schedule = arrivals(rate, requests, seed)
            return await open_loop(session, url, body, schedule, max_connections)
        return await closed_loop(session, url, body, concurrency, requests)


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def report(results: list[Result], ttft_target: float, tpot_target: float) -> dict:
    """All times in milliseconds."""
    good = [r for r in results if r.ok]
    ends = [r.token_times[-1] for r in good] or [max(r.sent for r in results)]
    seconds = max(ends) - min(r.scheduled for r in results)
    met = [r for r in good if r.ttft * 1000 <= ttft_target and r.tpot * 1000 <= tpot_target]
    gaps = [b - a for r in good for a, b in zip(r.token_times, r.token_times[1:], strict=False)]

    def spread(values: list[float]) -> dict:
        return {f"p{p}": round(percentile(values, p) * 1000, 1) for p in (50, 95, 99)}

    out = {
        "requests": len(results),
        "failed": len(results) - len(good),
        "errors": sorted({r.error for r in results if r.error}),
        "seconds": round(seconds, 2),
        "requests_per_second": round(len(good) / seconds, 2),
        "tokens_per_second": round(sum(r.tokens for r in good) / seconds, 1),
        "goodput_per_second": round(len(met) / seconds, 2),
        "met_target_percent": round(100 * len(met) / len(results), 1),
    }
    if good:
        out["ttft_ms"] = spread([r.ttft for r in good])
        out["ttft_from_send_ms"] = spread([r.ttft_from_send for r in good])
        out["tpot_ms"] = spread([r.tpot for r in good])
        out["itl_ms"] = spread(gaps) if gaps else None
        out["late_sends_ms"] = spread([r.sent - r.scheduled for r in good])
    return out


def print_report(stats: dict) -> None:
    for key, value in stats.items():
        if isinstance(value, dict):
            value = "  ".join(f"{name} {number:>8}" for name, number in value.items())
        elif isinstance(value, list):
            value = ", ".join(value) or "none"
        print(f"{key:<20} {value}")


def recording(results: list[Result]) -> list[list]:
    """The raw streams with offsets in ms from when each request was sent."""
    return [[[round((at - r.sent) * 1000, 1), line] for at, line in r.lines] for r in results]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", required=True, help="base URL ending in /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Explain what a load balancer does.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--extra-body", type=json.loads, default={}, help="JSON merged into the request"
    )
    parser.add_argument("--requests", type=int, default=20)
    load = parser.add_mutually_exclusive_group(required=True)
    load.add_argument("--rate", type=float, help="open loop: average requests per second")
    load.add_argument("--concurrency", type=int, help="closed loop: number of workers")
    parser.add_argument("--max-connections", type=int, help="open loop: requests in flight")
    parser.add_argument("--ttft-target", type=float, default=500, help="ms")
    parser.add_argument("--tpot-target", type=float, default=50, help="ms")
    parser.add_argument("--timeout", type=float, default=120, help="seconds per request")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="also write the report here")
    parser.add_argument("--record", type=Path, help="write the raw streams here")
    args = parser.parse_args(argv)
    if args.requests < 1 or (args.rate or args.concurrency or 0) <= 0:
        parser.error("--requests, --rate and --concurrency must be above 0")
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **args.extra_body,
    }
    results = asyncio.run(
        run(
            args.url.rstrip("/"),
            body,
            requests=args.requests,
            rate=args.rate,
            concurrency=args.concurrency,
            max_connections=args.max_connections,
            seed=args.seed,
            timeout=args.timeout,
        )
    )
    stats = report(results, args.ttft_target, args.tpot_target)
    print_report(stats)
    if args.json:
        args.json.write_text(json.dumps(stats, indent=2) + "\n", "utf-8")
    if args.record:
        args.record.write_text(json.dumps(recording(results)) + "\n", "utf-8")
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
