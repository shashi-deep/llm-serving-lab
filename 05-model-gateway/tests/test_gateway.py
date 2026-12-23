import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import aiohttp
import pytest

ROOT = Path(__file__).parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gw = load("gateway")
fakes = load("fakes")
FakeBackend, ask, serve = fakes.FakeBackend, fakes.ask, fakes.serve


def through_gateway(faults, scenario, **settings):
    """Run scenario(url, fake backends, gateway) with a gateway in front of the fakes."""
    options = {"first_token_timeout": 0.3, "idle_timeout": 0.3, **settings}

    async def main():
        fake = [FakeBackend(f) for f in faults]
        async with serve(fake[0].app()) as u0, serve(fake[-1].app()) as u1:
            urls = [u0, u1][: len(faults)]
            gateway = gw.Gateway([gw.Backend(u) for u in urls], gw.Settings(**options))
            async with serve(gateway.app()) as url:
                return await scenario(url, fake, gateway)

    return asyncio.run(main())


@pytest.mark.parametrize("fault", ["503", "hang", "early-error"])
def test_a_failure_before_any_text_moves_to_the_next_backend(fault):
    async def scenario(url, fake, gateway):
        return await ask(url), [f.requests for f in fake]

    answer, requests = through_gateway([fault, "ok"], scenario)
    assert answer["done"] and answer["words"] == 8 and answer["error"] is None
    assert answer["headers"]["X-Gateway-Backend"] == "1"
    assert requests == [1, 1]


@pytest.mark.parametrize("fault", ["cut", "short", "stall", "error-event", "bytes", "number"])
def test_a_failure_after_the_first_text_is_reported_and_never_retried(fault):
    async def scenario(url, fake, gateway):
        return await ask(url), [f.requests for f in fake], gateway.breakers[0].failures

    answer, requests, failures = through_gateway([fault, "ok"], scenario)
    assert answer["words"] == 3
    assert not answer["done"]
    assert answer["error"].startswith("The answer is incomplete")
    assert requests == [1, 0]
    assert failures == 1


def test_a_request_the_client_got_wrong_is_not_retried():
    async def scenario(url, fake, gateway):
        return await ask(url), [f.requests for f in fake], gateway.breakers[0].failures

    answer, requests, failures = through_gateway(["400", "ok"], scenario)
    assert answer["status"] == 400
    assert requests == [1, 0]
    assert failures == 0


@pytest.mark.parametrize("body", ["[]", "not json"])
def test_a_body_that_is_not_a_json_object_gets_a_400(body):
    async def scenario(url, fake, gateway):
        async with (
            aiohttp.ClientSession() as session,
            session.post(f"{url}/chat/completions", data=body) as response,
        ):
            return response.status, fake[0].requests

    assert through_gateway(["ok"], scenario) == (400, 0)


def test_requests_without_streaming_also_fall_back():
    async def scenario(url, fake, gateway):
        return await ask(url, stream=False)

    assert through_gateway(["503", "ok"], scenario)["status"] == 200


def test_the_breaker_stops_sending_and_then_tests_with_one_request():
    async def scenario(url, fake, gateway):
        for _ in range(6):
            assert (await ask(url))["done"]
        while_down = fake[0].requests
        fake[0].fault = "ok"
        await asyncio.sleep(0.35)
        await asyncio.gather(*(ask(url) for _ in range(5)))
        probes = fake[0].requests - while_down
        await ask(url)
        return while_down, probes, fake[0].requests - while_down

    while_down, probes, after = through_gateway(
        ["503", "ok"], scenario, breaker_limit=3, breaker_cool_off=0.3
    )
    assert while_down == 3
    assert probes == 1  # five requests at once, but only one goes to the unproven backend
    assert after == 2


def test_breaker_reopens_when_the_test_request_fails():
    now = [0.0]
    breaker = gw.Breaker(limit=2, cool_off=10, clock=lambda: now[0])
    for _ in range(2):
        breaker.finish(False, breaker.start())
    assert not breaker.allows()
    now[0] = 10
    assert breaker.allows()
    breaker.finish(False, breaker.start())
    assert not breaker.allows()
    now[0] = 20
    breaker.finish(None, breaker.start())  # the client left, so the test said nothing
    assert breaker.allows()


def test_an_older_request_that_ends_does_not_allow_a_second_test_request():
    now = [0.0]
    breaker = gw.Breaker(limit=1, cool_off=10, clock=lambda: now[0])
    older = breaker.start()
    breaker.finish(False, breaker.start())
    now[0] = 10
    test = breaker.start()
    breaker.finish(None, older)
    assert not breaker.allows()
    breaker.finish(True, test)
    assert breaker.allows()


def test_the_budget_limits_retries_when_everything_is_down():
    async def scenario(url, fake, gateway):
        for _ in range(100):
            assert (await ask(url))["status"] == 503
        return sum(f.requests for f in fake)

    # The breaker limit is out of reach here. 100 first tries + 5 in reserve + 100 * 0.2 earned.
    total = through_gateway(["503", "503"], scenario, breaker_limit=10**6)
    assert 100 < total <= 125


def test_the_backend_is_released_when_the_client_leaves():
    async def scenario(url, fake, gateway):
        async with aiohttp.ClientSession() as session:
            body = {"stream": True, "messages": []}
            response = await session.post(f"{url}/chat/completions", json=body)
            await response.content.readline()
            busy = fake[0].active
            response.close()
        await asyncio.sleep(0.3)
        return busy, fake[0].active, gateway.breakers[0].failures, fake[1].requests

    result = through_gateway(["stall", "ok"], scenario, idle_timeout=20)
    assert result == (1, 0, 0, 0)


def test_model_names_can_differ_per_backend():
    async def main():
        fake = FakeBackend()
        async with serve(fake.app()) as url:
            gateway = gw.Gateway([gw.Backend(url, model="local-name")])
            async with serve(gateway.app()) as front:
                await ask(front)
        return fake.last_model

    assert asyncio.run(main()) == "local-name"


def test_what_counts_as_output():
    def event(delta, **extra):
        return "data: " + json.dumps({"choices": [{"delta": delta, **extra}]}) + "\n\n"

    assert not gw.has_output(event({"role": "assistant", "content": ""}))
    assert gw.has_output(event({"content": "Hi"}))
    assert gw.has_output(event({"tool_calls": [{"index": 0}]}))
    assert gw.has_output(event({}, finish_reason="stop"))
