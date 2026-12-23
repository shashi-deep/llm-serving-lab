"""Compare the linter's estimates with a prefix cache that uses real tokens (run in CI).

Two containers do the counting. vLLM's render service applies the Qwen2.5 chat template and
tokenizer; it loads no weights and generates nothing. llm-d-inference-sim keeps a simulated prefix
cache over those tokens and reports `cached_tokens` for each request.
"""

from __future__ import annotations

import asyncio
import sys

import aiohttp

import cachelint
import demo

ALLOWED = 10  # percentage points


async def cached_percent(url: str, requests: list[dict]) -> int:
    prompt = cached = 0
    async with aiohttp.ClientSession() as session:
        for i, request in enumerate(requests):
            body = request | {"model": "Qwen/Qwen2.5-0.5B-Instruct", "max_tokens": 1}
            async with session.post(f"{url}/chat/completions", json=body) as response:
                reply = await response.json()
                if response.status != 200:
                    raise SystemExit(f"HTTP {response.status}: {reply}")
            if i:
                usage = reply["usage"]
                prompt += usage["prompt_tokens"]
                cached += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return round(100 * cached / prompt)


async def main(url: str) -> int:
    print(f"{'5 requests each':<39}{'linter':>8}{'simulated cache':>17}")
    failed = False
    for number, (name, (engine, build)) in enumerate(demo.CASES.items()):
        if engine != "vllm":
            continue
        requests = build()
        for r in requests:  # a different opening, so one case cannot reuse another's blocks
            text = f"Shop {number}{number}{number}.\n{r['messages'][0]['content']}"
            r["messages"] = [{"role": "system", "content": text}, *r["messages"][1:]]
        estimate = cachelint.lint(requests, engine)["now_percent"]
        counted = await cached_percent(url, requests)
        failed |= abs(estimate - counted) > ALLOWED
        print(f"{name:<39}{estimate:>7}%{counted:>16}%")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1")))
