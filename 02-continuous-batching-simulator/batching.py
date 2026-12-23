"""Simulate static and continuous batching for an LLM server.

uv run python batching.py demo        a three-request case, then a random workload
uv run python batching.py sweep       how the per-step token budget moves TTFT and ITL

Nothing here runs a model. One step of the engine takes

    step + prefill_token * prompt tokens processed + decode_seq * sequences decoding

milliseconds, and the simulator only decides which requests go into each step.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Costs:
    """Milliseconds. Chosen to be easy to follow, not measured on any GPU."""

    step: float = 5.0
    prefill_token: float = 0.1
    decode_seq: float = 0.2


@dataclass(eq=False)
class Request:
    name: str
    arrival: float
    prompt: int
    output: int
    prefilled: int = 0
    emitted: list[float] = field(default_factory=list)  # when each output token came out

    @property
    def done(self) -> bool:
        return len(self.emitted) == self.output


@dataclass(frozen=True)
class Step:
    start: float
    end: float
    prefill: dict[str, int]  # request name -> prompt tokens processed
    decode: list[str]
    padding: int = 0  # slots held by finished requests


def static_batching(requests: list[Request], slots: int, costs: Costs) -> list[Step]:
    """Fill a batch, run it until its longest request is done, then take the next batch."""
    waiting = sorted(requests, key=lambda r: r.arrival)
    now, steps = 0.0, []
    while waiting:
        now = max(now, waiting[0].arrival)
        batch = [r for r in waiting if r.arrival <= now][:slots]
        waiting = [r for r in waiting if r not in batch]

        end = now + costs.step + costs.prefill_token * sum(r.prompt for r in batch)
        for r in batch:
            r.prefilled = r.prompt
            r.emitted.append(end)
        steps.append(Step(now, end, {r.name: r.prompt for r in batch}, []))
        now = end
        while active := [r for r in batch if not r.done]:
            # Finished requests stay in the tensor as padding, so the step costs a full batch.
            end = now + costs.step + costs.decode_seq * len(batch)
            for r in active:
                r.emitted.append(end)
            padding = len(batch) - len(active)
            steps.append(Step(now, end, {}, [r.name for r in active], padding))
            now = end
    return steps


def continuous_batching(
    requests: list[Request], slots: int, costs: Costs, budget: int | None = None
) -> list[Step]:
    """Choose the batch again at every step.

    Requests that are generating always go first and take one token each. What is left of the
    token budget goes to prompts, first come first served, and a long prompt is cut into chunks.
    With budget=None every waiting prompt that has a slot is processed whole.
    """
    if slots < 1 or (budget is not None and budget < 1):
        raise ValueError("slots and budget must be at least 1")
    waiting = sorted(requests, key=lambda r: r.arrival)
    running: list[Request] = []
    now, steps = 0.0, []
    while waiting or running:
        if not running:
            now = max(now, waiting[0].arrival)
        left = math.inf if budget is None else budget

        decoding = [r for r in running if r.prefilled == r.prompt][: int(min(left, slots))]
        left -= len(decoding)
        prefill: dict[str, int] = {}
        chunks: list[tuple[Request, int]] = []
        for r in [r for r in running if r.prefilled < r.prompt] + waiting:
            if left <= 0 or r.arrival > now:
                break
            if r not in running:
                if len(running) == slots:
                    break
                running.append(r)
            size = int(min(left, r.prompt - r.prefilled))
            chunks.append((r, size))
            prefill[r.name] = size
            left -= size
        waiting = [r for r in waiting if r not in running]

        work = costs.prefill_token * sum(prefill.values()) + costs.decode_seq * len(decoding)
        end = now + costs.step + work
        for r, size in chunks:
            r.prefilled += size
            if r.prefilled == r.prompt:
                r.emitted.append(end)  # the last prompt chunk also yields the first token
        for r in decoding:
            r.emitted.append(end)
        steps.append(Step(now, end, prefill, [r.name for r in decoding]))
        running = [r for r in running if not r.done]
        now = end
    return steps


# --- reporting --------------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def summary(requests: list[Request], steps: list[Step]) -> dict[str, float]:
    ttft = [r.emitted[0] - r.arrival for r in requests]
    gaps = [b - a for r in requests for a, b in zip(r.emitted, r.emitted[1:], strict=False)]
    finished = [r.emitted[-1] - r.arrival for r in requests]
    decode_slots = sum(len(s.decode) + s.padding for s in steps)
    seconds = (steps[-1].end - min(r.arrival for r in requests)) / 1000
    return {
        "tok/s": sum(r.output for r in requests) / seconds,
        "ttft p50": percentile(ttft, 50),
        "ttft p95": percentile(ttft, 95),
        "itl p50": percentile(gaps, 50),
        "itl p99": percentile(gaps, 99),
        "done p95": percentile(finished, 95),
        "wasted": 100 * sum(s.padding for s in steps) / decode_slots,
    }


def workload(count: int, per_second: float, seed: int) -> list[Request]:
    """Poisson arrivals with long-tailed prompt and output lengths."""
    rng, now, out = random.Random(seed), 0.0, []
    for i in range(count):
        now += rng.expovariate(per_second) * 1000
        prompt = min(8000, max(16, round(rng.lognormvariate(math.log(500), 1.0))))
        output = min(1000, max(2, round(rng.lognormvariate(math.log(120), 0.8))))
        out.append(Request(f"r{i}", now, prompt, output))
    return out


def print_timeline(steps: list[Step], requests: list[Request]) -> None:
    print("  start   end  " + "".join(f"{r.name:<12}" for r in requests).rstrip())
    for s in steps:
        cells = []
        for r in requests:
            if r.name in s.prefill:
                cells.append(f"prompt {s.prefill[r.name]}")
            else:
                cells.append("token" if r.name in s.decode else ".")
        print(f"{s.start:>7.0f}{s.end:>6.0f}  " + "".join(f"{c:<12}" for c in cells).rstrip())


COLUMNS = ("tok/s", "ttft p50", "ttft p95", "itl p50", "itl p99", "done p95", "wasted")


def print_row(label: str, stats: dict[str, float]) -> None:
    cells = "".join(f"{stats[c]:>9.0f}{'%' if c == 'wasted' else ' '}" for c in COLUMNS)
    print(f"{label:<14}{cells}".rstrip())


SIMPLE_COSTS = Costs(step=10, prefill_token=1, decode_seq=1)


def simple_case() -> list[Request]:
    return [Request("A", 0, 10, 4), Request("B", 0, 10, 1), Request("C", 0, 10, 2)]


def cmd_demo() -> None:
    print("Three requests, two slots. Each step: 10 ms + 1 per prompt token + 1 per sequence.")
    for title, engine in (("Static", static_batching), ("Continuous", continuous_batching)):
        requests = simple_case()
        print(f"\n{title} batching")
        print_timeline(engine(requests, 2, SIMPLE_COSTS), requests)
    print("\n400 random requests, 6 per second, 32 slots. Times in ms.\n")
    print(" " * 14 + "".join(f"{c:>9} " for c in COLUMNS).rstrip())
    for label, engine in (("static", static_batching), ("continuous", continuous_batching)):
        requests = workload(400, 6, seed=1)
        print_row(label, summary(requests, engine(requests, 32, Costs())))


def cmd_sweep() -> None:
    print("Continuous batching, the same 400 requests, different token budgets per step.\n")
    print(f"{'budget':<14}" + "".join(f"{c:>9} " for c in COLUMNS[:-1]).rstrip())
    for budget in (64, 128, 256, 512, 2048, 8192, None):
        requests = workload(400, 6, seed=1)
        stats = summary(requests, continuous_batching(requests, 32, Costs(), budget))
        cells = "".join(f"{stats[c]:>9.0f} " for c in COLUMNS[:-1]).rstrip()
        print(f"{budget or 'no limit':<14}{cells}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["demo", "sweep"])
    args = parser.parse_args(argv)
    cmd_demo() if args.command == "demo" else cmd_sweep()
    return 0


if __name__ == "__main__":
    sys.exit(main())
