"""A gateway in front of several OpenAI-compatible model servers.

uv run python gateway.py --port 8080 --backend http://gpu-1:8000/v1 --backend http://gpu-2:8000/v1

Backends are tried in the order given. Until the first piece of text arrives, a failure moves the
request to the next backend. After that the client has seen part of an answer, so the gateway
reports the error in the stream instead of starting again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

import aiohttp
from aiohttp import web

log = logging.getLogger("gateway")
RETRYABLE = {429, 500, 502, 503, 504}  # other 4xx codes would fail the same way anywhere


class BackendError(Exception):
    """The backend failed in a way that another backend might not."""


class Breaker:
    """Stop sending to a backend after several failures in a row, then test it with one request."""

    def __init__(self, limit: int, cool_off: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.cool_off, self.clock = limit, cool_off, clock
        self.failures = 0
        self.open_until: float | None = None
        self.probing = False

    def allows(self) -> bool:
        if self.open_until is None:
            return True
        return self.clock() >= self.open_until and not self.probing

    def start(self) -> bool:
        """Count a request in. Returns True if it is the test request."""
        probe = self.open_until is not None
        self.probing = self.probing or probe
        return probe

    def finish(self, ok: bool | None, probe: bool) -> None:
        """ok is None when the client left, which says nothing about the backend."""
        if probe:  # an older request that ends now must not make room for a second test
            self.probing = False
        if ok:
            self.failures, self.open_until = 0, None
        elif ok is False:
            self.failures += 1
            if probe or self.failures >= self.limit:
                self.open_until = self.clock() + self.cool_off


class RetryBudget:
    """Each request earns a fraction of a retry, so retries cannot multiply the load."""

    def __init__(self, ratio: float, reserve: float):
        self.ratio, self.reserve, self.balance = ratio, reserve, reserve

    def earn(self) -> None:
        self.balance = min(self.reserve, self.balance + self.ratio)

    def spend(self) -> bool:
        if self.balance < 1:
            return False
        self.balance -= 1
        return True


@dataclass
class Backend:
    url: str
    model: str | None = None  # replaces the client's model name if set


@dataclass
class Settings:
    first_token_timeout: float = 30.0
    whole_answer_timeout: float = 300.0  # for requests that do not stream
    idle_timeout: float = 15.0  # longest silence once text has started
    max_attempts: int = 3
    retry_ratio: float = 0.2
    retry_reserve: float = 5.0
    breaker_limit: int = 3
    breaker_cool_off: float = 10.0


@dataclass
class Gateway:
    backends: list[Backend]
    settings: Settings = field(default_factory=Settings)

    def __post_init__(self) -> None:
        s = self.settings
        self.budget = RetryBudget(s.retry_ratio, s.retry_reserve)
        self.breakers = [Breaker(s.breaker_limit, s.breaker_cool_off) for _ in self.backends]

    def app(self) -> web.Application:
        app = web.Application(client_max_size=32 * 2**20)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.cleanup_ctx.append(self.client_session)
        return app

    async def client_session(self, app: web.Application) -> AsyncIterator[None]:
        connector = aiohttp.TCPConnector(limit=0)
        timeout = aiohttp.ClientTimeout(total=None)  # each phase has its own timeout below
        async with aiohttp.ClientSession(
            connector=connector, timeout=timeout, read_bufsize=2**20
        ) as self.session:
            yield

    async def chat(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
        except ValueError:
            return problem(400, "the request body is not JSON")
        if not isinstance(body, dict):
            return problem(400, "the request body is not a JSON object")
        self.budget.earn()
        tried: list[int] = []
        while len(tried) < self.settings.max_attempts:
            allowed = [i for i, breaker in enumerate(self.breakers) if breaker.allows()]
            fresh = [i for i in allowed if i not in tried]
            if not fresh or (tried and not self.budget.spend()):
                break
            index = fresh[0]
            tried.append(index)
            breaker, ok = self.breakers[index], None
            probe = breaker.start()
            try:
                response, ok = await self.attempt(request, body, index, len(tried))
                return response
            except BackendError as error:
                ok = False
                log.warning("%s failed: %s", self.backends[index].url, error)
            finally:
                breaker.finish(ok, probe)
        response = problem(503, f"no backend could answer ({len(tried)} tried)")
        response.headers["Retry-After"] = str(max(1, round(self.settings.breaker_cool_off)))
        return response

    async def attempt(
        self, request: web.Request, body: dict, index: int, number: int
    ) -> tuple[web.StreamResponse, bool | None]:
        """Try one backend. Returns the response and whether the backend did its job.

        Raises BackendError only while nothing has been sent to the client.
        """
        backend, s = self.backends[index], self.settings
        headers = {"X-Gateway-Backend": str(index), "X-Gateway-Attempts": str(number)}
        if backend.model:
            body = body | {"model": backend.model}
        try:
            limit = s.first_token_timeout if body.get("stream") else s.whole_answer_timeout
            async with asyncio.timeout(limit) as deadline:
                async with self.session.post(
                    f"{backend.url}/chat/completions", json=body
                ) as upstream:
                    if upstream.status in RETRYABLE:
                        raise BackendError(f"HTTP {upstream.status}")
                    if upstream.status != 200 or not body.get("stream"):
                        data = await upstream.read()
                        headers["Content-Type"] = upstream.headers.get("Content-Type", "")
                        return web.Response(
                            status=upstream.status, body=data, headers=headers
                        ), True
                    # Hold everything back until there is text. A role on its own is not text.
                    held = []
                    async for event in events(upstream):
                        held.append(event)
                        if has_output(event):
                            break
                    deadline.reschedule(None)
                    return await self.pass_on(request, upstream, held, headers)
        except TimeoutError:
            raise BackendError("no text in time") from None
        except aiohttp.ClientError as error:
            raise BackendError(type(error).__name__) from None

    async def pass_on(
        self,
        request: web.Request,
        upstream: aiohttp.ClientResponse,
        held: list[str],
        headers: dict[str, str],
    ) -> tuple[web.StreamResponse, bool | None]:
        """From here on the client has part of the answer, so there is no second try."""
        response = web.StreamResponse(headers=headers | {"Content-Type": "text/event-stream"})
        rest = events(upstream)
        reason, event = None, "".join(held)
        try:
            await response.prepare(request)
            await response.write(event.encode())
            while not is_done(event):
                event, reason = await self.next_event(rest)
                if reason:
                    log.warning("%s failed after the first text: %s", upstream.url, reason)
                    message = f"The answer is incomplete: {reason}."
                    error = {"error": {"message": message, "type": "stream_interrupted"}}
                    event = f"data: {json.dumps(error)}\n\n"
                await response.write(event.encode())
                if reason:
                    break  # without sending [DONE]
            await response.write_eof()
        except ConnectionResetError:
            return response, None  # the client left
        return response, reason is None

    async def next_event(self, rest: AsyncIterator[str]) -> tuple[str, str | None]:
        """The next event, or the reason there is none."""
        try:
            async with asyncio.timeout(self.settings.idle_timeout):
                return await anext(rest), None
        except TimeoutError:
            return "", "the backend went silent"
        except BackendError as error:
            return "", str(error)
        except aiohttp.ClientError:
            return "", "the connection to the backend was lost"


async def events(upstream: aiohttp.ClientResponse) -> AsyncIterator[str]:
    """Whole server-sent events. An event stream that just stops, or reports an error, failed."""
    lines: list[str] = []
    while True:
        try:
            line = (await upstream.content.readline()).decode("utf-8")
        except ValueError:  # not UTF-8, or longer than aiohttp's read buffer allows
            raise BackendError("the backend sent a line that cannot be read") from None
        if not line:
            break
        lines.append(line)
        if line.strip():
            continue
        event, lines = "".join(lines), []
        if event.strip():
            if any(p.get("error") for p in payloads(event)):
                raise BackendError("the backend sent an error event")
            yield event
            if is_done(event):
                return
    raise BackendError("the stream ended without [DONE]")


def payloads(event: str) -> list[dict]:
    data = [x[5:].strip() for x in event.splitlines() if x.startswith("data:")]
    try:
        found = [json.loads(x) for x in data if x and x != "[DONE]"]
    except ValueError:
        raise BackendError("the backend sent something that is not JSON") from None
    if not all(isinstance(x, dict) for x in found):
        raise BackendError("the backend sent something that is not a JSON object")
    return found


def is_done(event: str) -> bool:
    return any(x[5:].strip() == "[DONE]" for x in event.splitlines() if x.startswith("data:"))


def has_output(event: str) -> bool:
    for payload in payloads(event):
        for choice in payload.get("choices") or []:
            delta = choice.get("delta") or {}
            if choice.get("finish_reason") or any(v for k, v in delta.items() if k != "role"):
                return True
    return is_done(event)


def problem(status: int, message: str) -> web.Response:
    return web.json_response({"error": {"message": message, "type": "gateway"}}, status=status)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backend", action="append", required=True, metavar="URL[=MODEL]")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    backends = []
    for item in args.backend:
        url, _, model = item.partition("=")
        backends.append(Backend(url.rstrip("/"), model or None))
    # Without handler_cancellation a request goes on using the GPU after its client has left.
    web.run_app(Gateway(backends).app(), host=args.host, port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
