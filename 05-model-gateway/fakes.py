"""Fake model servers that fail in chosen ways, a simple proxy to compare with, and a client."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import aiohttp
from aiohttp import web

WORDS = [f"word{i} " for i in range(8)]


class FakeBackend:
    """fault: ok, 503, 400, hang, early-error, cut, short, stall, error-event, bytes or number."""

    def __init__(self, fault: str = "ok"):
        self.fault = fault
        self.requests = 0
        self.active = 0
        self.last_model = None

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.chat)
        return app

    async def chat(self, request: web.Request) -> web.StreamResponse:
        self.requests += 1
        self.active += 1
        try:
            return await self.reply(request)
        finally:
            self.active -= 1

    async def reply(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.last_model = body.get("model")
        if self.fault in ("503", "400"):
            return web.json_response({"error": {"message": "no"}}, status=int(self.fault))
        if self.fault == "hang":
            await asyncio.sleep(30)
        if not body.get("stream"):
            return web.json_response({"choices": [{"message": {"content": "".join(WORDS)}}]})
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await send(response, {"choices": [{"delta": {"role": "assistant", "content": ""}}]})
        if self.fault == "early-error":
            await send(response, {"error": {"message": "out of memory"}})
            return response
        for i, word in enumerate(WORDS):
            await asyncio.sleep(0.01)
            if i == 3 and self.fault == "cut":
                request.transport.close()
                return response
            if i == 3 and self.fault == "short":
                return response  # a clean end of the HTTP response, but half an answer
            if i == 3 and self.fault == "stall":
                await asyncio.sleep(30)
            if i == 3 and self.fault == "error-event":
                await send(response, {"error": {"message": "out of memory"}})
                return response
            if i == 3 and self.fault in ("bytes", "number"):
                await response.write(b"data: \xff\n\n" if self.fault == "bytes" else b"data: 1\n\n")
            await send(response, {"choices": [{"delta": {"content": word}}]})
        await response.write(b"data: [DONE]\n\n")
        return response


async def send(response: web.StreamResponse, payload: dict) -> None:
    await response.write(f"data: {json.dumps(payload)}\n\n".encode())


def simple_proxy(url: str) -> web.Application:
    """What a first version often looks like: three tries, then copy bytes until they stop."""

    async def chat(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        async with aiohttp.ClientSession() as session:
            for _ in range(3):
                async with session.post(f"{url}/chat/completions", data=body) as upstream:
                    if upstream.status >= 500:
                        continue
                    response = web.StreamResponse(status=upstream.status)
                    await response.prepare(request)
                    try:
                        async for chunk in upstream.content.iter_any():
                            await response.write(chunk)
                    except aiohttp.ClientError:
                        pass
                    return response
        return web.json_response({"error": {"message": "upstream failed"}}, status=502)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    return app


@asynccontextmanager
async def serve(app: web.Application):
    runner = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=0.1)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}/v1"
    finally:
        await runner.cleanup()


async def ask(url: str, *, stream: bool = True, give_up: float = 5) -> dict:
    """Ask one question and note what a client can tell about the answer."""
    out = {"status": None, "words": 0, "done": False, "error": None, "headers": {}}
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": stream}
    try:
        async with (
            asyncio.timeout(give_up),
            aiohttp.ClientSession() as session,
            session.post(f"{url}/chat/completions", json=body) as response,
        ):
            out["status"], out["headers"] = response.status, response.headers
            if response.status != 200 or not stream:
                reply = await response.json()
                out["error"] = (reply.get("error") or {}).get("message")
                return out
            async for raw in response.content:
                data = raw.decode().removeprefix("data:").strip()
                if data == "[DONE]":
                    out["done"] = True
                elif data:
                    event = json.loads(data)
                    if "error" in event:
                        out["error"] = event["error"]["message"]
                    for choice in event.get("choices", []):
                        out["words"] += bool(choice["delta"].get("content"))
    except TimeoutError:
        out["error"] = "client gave up waiting"
    except aiohttp.ClientError as error:
        out["error"] = type(error).__name__
    return out
