"""Run the linter on one invented support agent, sent correctly and then broken in several ways."""

from __future__ import annotations

import argparse
import json
import random
import uuid
from pathlib import Path

import cachelint

RULES = [
    "Greet the customer once and do not repeat the greeting later in the conversation.",
    "Look up the order before you answer any question about delivery, refunds or damage.",
    "Never promise a delivery date that the tracking tool did not return.",
    "Refunds above 200 euros need a human agent, so open a ticket and say so.",
    "If two orders match, list both with their dates and ask which one is meant.",
    "Quote prices exactly as the catalogue tool returns them, including the currency.",
    "Do not ask for card numbers, passwords or identity documents under any circumstances.",
    "Keep answers under 120 words unless the customer asks for detail.",
]
SYSTEM = "You are the support assistant of an invented shop.\n" + "\n".join(
    f"{i}. {RULES[i % len(RULES)]}" for i in range(1, 41)
)
TOOL_NAMES = ["cancel_order", "find_order", "get_price", "open_ticket", "refund", "track_parcel"]
TURNS = [
    "Where is my order?",
    "It is order 1042.",
    "Can I still change the address?",
    "Then please cancel it.",
    "Thanks. When do I get the money back?",
]


def tool(name: str) -> dict:
    parameters = {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "The order number, digits only."},
            "reason": {"type": "string", "description": "One sentence, in the customer's words."},
        },
        "required": ["order_id"],
    }
    text = f"{name.replace('_', ' ').capitalize()} in the shop system. Returns JSON."
    return {
        "type": "function",
        "function": {"name": name, "description": text, "parameters": parameters},
    }


def conversation() -> list[dict]:
    """Five requests. Each repeats everything before it, as chat APIs require."""
    requests, messages = [], [{"role": "system", "content": SYSTEM}]
    for turn in TURNS:
        messages = [*messages, {"role": "user", "content": turn}]
        requests.append(
            {"model": "m", "tools": [tool(n) for n in TOOL_NAMES], "messages": messages}
        )
        messages = [*messages, {"role": "assistant", "content": f"Answer to: {turn}"}]
    return requests


def edit_system(requests: list[dict], text_for) -> list[dict]:
    for i, r in enumerate(requests):
        r["messages"] = [{"role": "system", "content": text_for(i)}, *r["messages"][1:]]
    return requests


def time_in_system() -> list[dict]:
    return edit_system(conversation(), lambda i: f"Time: 2026-01-05T09:0{i}:12Z\n{SYSTEM}")


def id_in_system() -> list[dict]:
    rng = random.Random(0)
    ids = [uuid.UUID(int=rng.getrandbits(128), version=4) for _ in TURNS]
    return edit_system(conversation(), lambda i: f"Trace {ids[i]}\n{SYSTEM}")


def tools_from_a_set() -> list[dict]:
    rng, requests = random.Random(0), conversation()
    for r in requests:
        rng.shuffle(r["tools"])
    return requests


def unsorted_schema_keys() -> list[dict]:
    rng, requests = random.Random(1), conversation()
    for r in requests:
        for t in r["tools"]:
            items = list(t["function"]["parameters"].items())
            rng.shuffle(items)
            t["function"]["parameters"] = dict(items)
    return requests


def trimmed_history() -> list[dict]:
    requests = conversation()
    for r in requests[2:]:
        r["messages"] = [r["messages"][0], *r["messages"][3:]]  # drop the oldest exchange
    return requests


def to_anthropic(requests: list[dict], mark: str) -> list[dict]:
    """The same requests in Anthropic's format, with cache_control on one block."""
    out = []
    for i, r in enumerate(requests):
        tools = [
            {"name": f["name"], "description": f["description"], "input_schema": f["parameters"]}
            for f in (t["function"] for t in r["tools"])
        ]
        system = [
            {"type": "text", "text": SYSTEM},
            {"type": "text", "text": f"Time: 2026-01-05T09:0{i}:12Z"},
        ]
        system[["rules", "time"].index(mark)]["cache_control"] = {"type": "ephemeral"}
        body = {"model": "m", "system": system, "messages": r["messages"][1:]}
        out.append({**body, "tools": tools})
    return out


CASES = {
    "vllm: nothing wrong": ("vllm", conversation),
    "vllm: time at the top of the prompt": ("vllm", time_in_system),
    "vllm: request ID at the top": ("vllm", id_in_system),
    "vllm: tools in random order": ("vllm", tools_from_a_set),
    "vllm: schema keys in random order": ("vllm", unsorted_schema_keys),
    "vllm: oldest messages dropped": ("vllm", trimmed_history),
    "anthropic: breakpoint after the time": (
        "anthropic",
        lambda: to_anthropic(conversation(), "time"),
    ),
    "anthropic: breakpoint before the time": (
        "anthropic",
        lambda: to_anthropic(conversation(), "rules"),
    ),
    "anthropic: tools in random order": (
        "anthropic",
        lambda: to_anthropic(tools_from_a_set(), "rules"),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="also write each case as a .jsonl file here")
    args = parser.parse_args()
    print(f"{'5 requests each':<39}{'reusable':>8}{'after fixes':>13}  found")
    for name, (engine, build) in CASES.items():
        requests = build()
        result = cachelint.lint(requests, engine)
        rules = sorted({f.rule for row in result["rows"] for f in row["findings"]})
        print(
            f"{name:<39}{result['now_percent']:>7}%{result['fixed_percent']:>12}%  "
            f"{', '.join(rules) or '-'}"
        )
        if args.write:
            slug = name.replace(":", "").replace(" ", "-")
            lines = "".join(json.dumps(r) + "\n" for r in requests)
            (args.write / f"{slug}.jsonl").write_text(lines, "utf-8", newline="\n")


if __name__ == "__main__":
    main()
