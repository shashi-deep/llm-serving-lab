"""A stand-in for an LLM server: a fixed number of slots, a queue, and scripted delays."""

from __future__ import annotations

import asyncio
import json
import time

from aiohttp import web


class FakeServer:
    """Answers with `tokens` words. The first takes `ttft` seconds, the others `itl` each.

    With cut_after=N it drops the connection after N words.
    """

    def __init__(self, slots=4, ttft=0.1, itl=0.04, tokens=10, cut_after=None):
        self.slots, self.ttft, self.itl, self.tokens = slots, ttft, itl, tokens
        self.cut_after = cut_after

    @property
    def capacity(self) -> float:
        """Requests per second when every slot is busy."""
        return self.slots / (self.ttft + self.itl * (self.tokens - 1))

    async def __aenter__(self) -> FakeServer:
        self.gate = asyncio.Semaphore(self.slots)
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.chat)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{self.runner.addresses[0][1]}/v1"
        return self

    async def __aexit__(self, *_) -> None:
        await self.runner.cleanup()

    async def chat(self, request: web.Request) -> web.StreamResponse:
        await request.read()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        # Like real servers, say who is speaking before there is any text.
        await self.event(response, {"role": "assistant", "content": ""})
        async with self.gate:
            due = time.perf_counter() + self.ttft
            for i in range(self.tokens):
                await asyncio.sleep(max(0, due - time.perf_counter()))
                if i == self.cut_after:
                    request.transport.close()
                    return response
                await self.event(response, {"content": f"word{i} "})
                due += self.itl
        usage = {"choices": [], "usage": {"completion_tokens": self.tokens}}
        await response.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
        return response

    @staticmethod
    async def event(response: web.StreamResponse, delta: dict) -> None:
        chunk = {"choices": [{"index": 0, "delta": delta}]}
        await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
