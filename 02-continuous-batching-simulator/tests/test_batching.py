import importlib.util
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("batching", Path(__file__).parents[1] / "batching.py")
b = importlib.util.module_from_spec(spec)
sys.modules["batching"] = b
spec.loader.exec_module(b)


def emitted(requests):
    return {r.name: r.emitted for r in requests}


# The expected times below follow from the cost formula, as the comments show. The costs are 10 ms
# per step, 1 ms per prompt token and 1 ms per decoding sequence. A, B and C have 10-token prompts
# and produce 4, 1 and 2 tokens. There are two slots.


def test_known_times_static():
    requests = b.simple_case()
    b.static_batching(requests, 2, b.SIMPLE_COSTS)
    # prompt A+B 10+20=30, then three steps of 10+2 because B stays as padding,
    # then prompt C 10+10=20 and one step of 10+1
    assert emitted(requests) == {"A": [30, 42, 54, 66], "B": [30], "C": [86, 97]}


def test_known_times_continuous():
    requests = b.simple_case()
    b.continuous_batching(requests, 2, b.SIMPLE_COSTS)
    # prompt A+B 30, then A's token and C's prompt together 10+1+10=21, then 10+2, then 10+1
    assert emitted(requests) == {"A": [30, 51, 63, 74], "B": [30], "C": [51, 63]}


def test_known_times_continuous_with_a_budget_of_6_tokens():
    requests = b.simple_case()
    b.continuous_batching(requests, 2, b.SIMPLE_COSTS, budget=6)
    # A6 | A4 B2 | a B5 | a B3 | a C5 | C5 | c    (capitals: prompt tokens, a and c: one token)
    # 16 |  16   |  16  |  14  |  16  | 15 | 11
    assert emitted(requests) == {"A": [32, 48, 62, 78], "B": [62], "C": [93, 104]}


def test_one_request_alone_follows_the_formula():
    for engine in (b.static_batching, b.continuous_batching):
        request = b.Request("only", 7, 100, 5)
        engine([request], 4, b.Costs(step=5, prefill_token=0.1, decode_seq=0.2))
        assert request.emitted[0] == pytest.approx(7 + 5 + 100 * 0.1)
        assert request.emitted[-1] == pytest.approx(request.emitted[0] + 4 * 5.2)


@pytest.mark.parametrize("limits", [{"slots": 0}, {"slots": 2, "budget": 0}])
def test_limits_that_allow_no_work_are_refused(limits):
    with pytest.raises(ValueError, match="at least 1"):
        b.continuous_batching(b.simple_case(), costs=b.SIMPLE_COSTS, **limits)


@pytest.mark.parametrize("budget", [None, 64, 512])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_token_is_lost_and_no_limit_is_broken(budget, seed):
    requests = b.workload(150, 6, seed)
    steps = b.continuous_batching(requests, 8, b.Costs(), budget)
    assert all(len(r.emitted) == r.output and r.prefilled == r.prompt for r in requests)
    assert all(r.emitted[0] > r.arrival for r in requests)
    for before, after in zip(steps, steps[1:], strict=False):
        assert after.start >= before.end
    for s in steps:
        assert len(s.prefill) + len(s.decode) <= 8
        assert budget is None or sum(s.prefill.values()) + len(s.decode) <= budget


def test_a_token_budget_bounds_the_longest_gap_between_tokens():
    costs, slots, budget = b.Costs(), 32, 256
    requests = b.workload(200, 6, seed=1)
    b.continuous_batching(requests, slots, costs, budget)
    longest = max(y - x for r in requests for x, y in zip(r.emitted, r.emitted[1:], strict=False))
    assert longest <= costs.step + costs.prefill_token * budget + costs.decode_seq * slots

    free = b.workload(200, 6, seed=1)
    b.continuous_batching(free, slots, costs, budget=None)
    assert max(y - x for r in free for x, y in zip(r.emitted, r.emitted[1:], strict=False)) > (
        5 * longest
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_continuous_wins_on_waiting_time_because_it_has_no_padding(seed):
    static, continuous = b.workload(150, 6, seed), b.workload(150, 6, seed)
    static_stats = b.summary(static, b.static_batching(static, 8, b.Costs()))
    continuous_stats = b.summary(continuous, b.continuous_batching(continuous, 8, b.Costs()))
    assert static_stats["wasted"] > 0
    assert continuous_stats["wasted"] == 0
    assert continuous_stats["ttft p95"] < static_stats["ttft p95"]
    assert continuous_stats["tok/s"] > static_stats["tok/s"]
