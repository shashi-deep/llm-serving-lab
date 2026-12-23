import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


loadtest = load("loadtest")
fake_server = load("fake_server")
Result = loadtest.Result

BODY = {"model": "fake", "messages": [], "stream": True}


def result(scheduled, sent, times, **extra):
    return Result(scheduled=scheduled, sent=sent, token_times=times, finished=True, **extra)


def go(server_options, **load_options):
    async def main():
        async with fake_server.FakeServer(**server_options) as server:
            return await loadtest.run(server.url, BODY, **load_options)

    return asyncio.run(main())


def test_metrics_of_one_known_request():
    # due at 10.0, sent at 10.3, tokens at 10.5, 10.6 and 10.9
    r = result(10.0, 10.3, [10.5, 10.6, 10.9])
    assert r.ttft == pytest.approx(0.5)
    assert r.ttft_from_send == pytest.approx(0.2)
    assert r.tpot == pytest.approx(0.2)
    stats = loadtest.report([r], ttft_target=600, tpot_target=250)
    assert stats["itl_ms"]["p50"] == pytest.approx(100)
    assert stats["itl_ms"]["p99"] == pytest.approx(300)


def test_goodput_needs_both_targets_and_counts_failures_as_missed():
    results = [
        result(0, 0, [0.1, 0.2]),  # good
        result(0, 0, [0.9, 1.0]),  # first token too late
        result(0, 0, [0.1, 2.0]),  # tokens too slow
        Result(scheduled=0, error="HTTP 503"),
    ]
    stats = loadtest.report(results, ttft_target=500, tpot_target=200)
    assert stats["failed"] == 1
    assert stats["met_target_percent"] == 25
    assert stats["goodput_per_second"] == 0.5  # one good request in 2.0 seconds


def test_role_chunk_is_not_the_first_token():
    r = Result(scheduled=0)
    r.feed('data: {"choices":[{"delta":{"role":"assistant","content":""}}]}', at=1)
    assert r.token_times == []
    r.feed('data: {"choices":[{"delta":{"content":"Hi"}}]}', at=2)
    r.feed('data: {"choices":[],"usage":{"completion_tokens":7}}', at=3)
    r.feed("data: [DONE]", at=3)
    assert r.token_times == [2] and r.tokens == 7 and r.finished


def test_open_loop_schedule_does_not_depend_on_the_server():
    first, second = loadtest.arrivals(5, 2000, seed=3), loadtest.arrivals(5, 2000, seed=3)
    assert first == second
    assert 2000 / first[-1] == pytest.approx(5, rel=0.1)


def test_waiting_for_a_connection_counts_as_waiting():
    # One slot needs 0.3 s per request, and 6 requests arrive at about 20 per second.
    slow = {"slots": 1, "ttft": 0.3, "itl": 0, "tokens": 1}
    capped = go(slow, requests=6, rate=20, max_connections=1)
    worst = max(capped, key=lambda r: r.ttft)
    assert worst.ttft_from_send < 0.6
    assert worst.ttft > 1.2


def test_closed_loop_never_has_more_requests_in_flight_than_workers():
    results = go({"slots": 8, "ttft": 0.05, "itl": 0, "tokens": 1}, requests=12, concurrency=2)
    assert len(results) == 12
    for r in results:
        others = [o for o in results if o is not r]
        assert sum(o.sent <= r.sent < o.token_times[-1] for o in others) <= 1


def test_open_loop_is_not_held_back_by_the_client_default_of_100_connections():
    results = go({"slots": 130, "ttft": 0.8, "itl": 0, "tokens": 1}, requests=130, rate=2000)
    assert all(r.ok for r in results)
    assert max(r.ttft for r in results) < 1.6  # a second round of connections would need 1.6 s


def test_a_stream_cut_in_the_middle_is_a_failure():
    results = go({"ttft": 0.05, "itl": 0.01, "cut_after": 3}, requests=2, concurrency=1)
    assert [len(r.token_times) for r in results] == [3, 3]
    assert not any(r.ok for r in results)
    assert loadtest.report(results, 500, 50)["goodput_per_second"] == 0


@pytest.mark.parametrize("load", [["--rate", "0"], ["--concurrency", "0"]])
def test_a_load_of_zero_is_refused(load, capsys):
    with pytest.raises(SystemExit):
        loadtest.main(["--url", "http://127.0.0.1:1/v1", "--model", "m", *load])
    assert "must be above 0" in capsys.readouterr().err


def test_recorded_streams_from_lm_studio_are_read_correctly():
    streams = json.loads((ROOT / "results" / "local-model-streams.json").read_text("utf-8"))
    for stream in streams:
        r = Result(scheduled=0)
        for at_ms, line in stream:
            r.feed(line, at_ms / 1000)
        assert r.ok and r.finished
        assert r.tokens == 64
        assert len(r.token_times) == 63  # counting chunks would miss a token
