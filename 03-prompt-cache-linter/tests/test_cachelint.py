import hashlib
import importlib.util
import json
import random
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


cachelint = load("cachelint")
demo = load("demo")


def rules(result):
    return {f.rule for row in result["rows"] for f in row["findings"]}


def chat(system, *turns):
    messages = [{"role": "system", "content": system}]
    return {"messages": messages + [{"role": "user", "content": t} for t in turns]}


EXPECTED = {
    "vllm: nothing wrong": set(),
    "vllm: time at the top of the prompt": {"timestamp"},
    "vllm: request ID at the top": {"random-id"},
    "vllm: tools in random order": {"tool-order"},
    "vllm: schema keys in random order": {"key-order"},
    "vllm: oldest messages dropped": {"history-edited"},
    "anthropic: breakpoint after the time": {"timestamp", "breakpoint-on-changing-block"},
    "anthropic: breakpoint before the time": set(),
    "anthropic: tools in random order": {"tool-order"},
}


@pytest.mark.parametrize("name", demo.CASES)
def test_each_broken_case_is_named_and_the_clean_ones_are_quiet(name):
    engine, build = demo.CASES[name]
    assert rules(cachelint.lint(build(), engine)) == EXPECTED[name]


@pytest.mark.parametrize("name", [n for n in demo.CASES if n.startswith("vllm")])
def test_the_after_fixes_estimate_is_what_the_fixed_requests_really_reach(name):
    requests = demo.CASES[name][1]()
    promised = cachelint.lint(requests, "vllm")["fixed_percent"]
    actual = cachelint.lint([cachelint.fixed(r) for r in requests], "vllm")["now_percent"]
    assert actual == pytest.approx(promised, abs=1)


def test_only_full_blocks_count():
    a, b = chat("x" * 300 + "A" * 300), chat("x" * 300 + "B" * 300)
    # 300 shared characters are 75 tokens, which is one full block of 64
    assert cachelint.reusable(a, b, "vllm", 64, 0) == 64
    assert cachelint.reusable(a, b, "vllm", 16, 0) == 64
    assert cachelint.reusable(a, b, "vllm", 8, 0) == 72


def test_the_last_token_is_always_computed_again():
    same = chat("x" * 512)  # exactly two blocks of 64 tokens
    assert cachelint.reusable(same, same, "vllm", 64, 0) == 64


def chained_hashes(text, size):
    """The scheme vLLM uses: hash each full block together with the hash of its parent."""
    out, parent = [], b""
    words = [text[i : i + 4] for i in range(0, len(text) - len(text) % 4, 4)]
    for i in range(0, len(words) - size + 1, size):
        parent = hashlib.sha256(parent + "|".join(words[i : i + size]).encode()).digest()
        out.append(parent)
    return out, len(words)


def test_reuse_matches_a_separate_implementation_with_hash_chains():
    rng = random.Random(5)
    for _ in range(300):
        shared = "".join(rng.choices("abc", k=rng.randrange(0, 900)))
        a, b = ("".join(rng.choices("abc", k=rng.randrange(1, 400))) for _ in range(2))
        first, second = chat(shared + a), chat(shared + b)
        size = rng.choice([8, 16, 64])
        cached = set(chained_hashes(shared + a, size)[0])
        mine, count = chained_hashes(shared + b, size)
        hit = 0
        for digest in mine[: (count - 1) // size]:
            if digest not in cached:
                break
            hit += size
        assert cachelint.reusable(first, second, "vllm", size, 0) == hit


def test_vllm_ignores_the_order_of_the_outer_tool_fields_but_not_of_the_schema():
    f = {"name": "n", "description": "d", "parameters": {"type": "object", "properties": {}}}
    swapped = dict(reversed(f.items()))
    inner = f | {"parameters": dict(reversed(f["parameters"].items()))}

    def request(function):
        return chat("s" * 400, "q") | {"tools": [{"type": "function", "function": function}]}

    assert cachelint.explain(request(f), request(swapped), "vllm") is None
    assert cachelint.explain(request(f), request(inner), "vllm").rule == "key-order"


def test_cache_salt_blocks_all_reuse():
    a, b = chat("x" * 2000) | {"cache_salt": "one"}, chat("x" * 2000) | {"cache_salt": "two"}
    result = cachelint.lint([a, b], "vllm")
    assert rules(result) == {"cache-salt"} and result["now_percent"] == 0


def test_requests_with_their_own_salt_are_compared_with_each_other():
    def tenant(salt, question):
        return chat("x" * 2000, question) | {"cache_salt": salt}

    result = cachelint.lint([tenant("a", "one"), tenant("b", "two"), tenant("a", "three")], "vllm")
    assert [f.rule for f in result["rows"][0]["findings"]] == ["cache-salt"]
    assert result["rows"][1]["findings"] == []
    assert result["rows"][1]["now"] > 400


def test_reuse_can_come_from_any_earlier_request():
    # Request 3 continues request 2, but its first key order matches request 1.
    def request(order, *turns):
        schema = {key: "z" * 400 for key in order}
        tool = {"type": "function", "function": {"name": "n", "parameters": schema}}
        return chat("s" * 400, *turns) | {"tools": [tool]}

    first, second, third = request("ab", "q"), request("ba", "q", "r"), request("ab", "q", "r", "s")
    row = cachelint.lint([first, second, third], "vllm")["rows"][1]
    assert row["now"] == cachelint.reusable(first, third, "vllm", 64, 0)
    assert row["now"] > cachelint.reusable(second, third, "vllm", 64, 0)


def test_a_new_question_on_the_same_prefix_is_not_a_finding():
    assert rules(cachelint.lint([chat("s" * 800, "one"), chat("s" * 800, "two")], "vllm")) == set()


def test_interleaved_conversations_are_compared_with_their_own_history():
    a1, b1 = chat("a" * 4000, "one"), chat("b" * 4000, "one")
    a2 = chat("a" * 4000, "one", "two")
    result = cachelint.lint([a1, b1, a2], "vllm")
    assert result["rows"][1]["now"] > 900
    assert result["rows"][1]["findings"] == []


def anthropic(count, mark):
    content = [{"type": "text", "text": f"part {i} " + "y" * 400} for i in range(count)]
    content[mark] = content[mark] | {"cache_control": {"type": "ephemeral"}}
    return {"messages": [{"role": "user", "content": content}]}


def test_anthropic_looks_back_20_blocks_and_no_further():
    first = anthropic(10, mark=9)
    assert cachelint.reusable(first, anthropic(29, mark=28), "anthropic", 0, 1) > 0
    assert cachelint.reusable(first, anthropic(30, mark=29), "anthropic", 0, 1) == 0


def test_a_breakpoint_beyond_the_lookback_is_named():
    result = cachelint.lint([anthropic(10, mark=9), anthropic(30, mark=29)], "anthropic", 64, 512)
    assert rules(result) == {"breakpoint-too-far"}
    result = cachelint.lint([anthropic(10, mark=9), anthropic(29, mark=28)], "anthropic", 64, 512)
    assert rules(result) == set()


def test_anthropic_needs_the_minimum_length_and_a_breakpoint():
    first = anthropic(10, mark=9)  # about 1,000 tokens
    assert cachelint.reusable(first, first, "anthropic", 0, 512) > 0
    assert cachelint.reusable(first, first, "anthropic", 0, 4096) == 0
    unmarked = json.loads(json.dumps(first).replace(', "cache_control": {"type": "ephemeral"}', ""))
    result = cachelint.lint([unmarked, unmarked], "anthropic", min_tokens=512)
    assert rules(result) == {"no-breakpoint"}


def test_command_line_exit_status():
    assert cachelint.main([str(ROOT / "examples" / "schema-keys.jsonl")]) == 1
