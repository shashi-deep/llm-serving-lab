"""Find what stops an LLM server from reusing its prompt cache between requests.

uv run python cachelint.py requests.jsonl --engine vllm
uv run python cachelint.py requests.jsonl --engine anthropic --min-tokens 1024

The file holds one request body per line, in the order they were sent. Each one is compared with the
earlier request it has most in common with, and the reuse estimate takes the best of all earlier
requests. Exit status is 1 if anything was found.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

CHARS_PER_TOKEN = 4  # a rough rule for English; good enough to compare before with after
LOOKBACK = 20  # Anthropic checks this many blocks back from each breakpoint
VOLATILE = {
    "timestamp": re.compile(
        r"\d{4}-\d\d-\d\d(?:[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?)?"
        r"|\b\d\d:\d\d(?::\d\d)?\b|\b1[5-9]\d{8}(?:\d{3})?\b"
    ),
    "random-id": re.compile(
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
        r"|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{12,}\b",
        re.IGNORECASE,
    ),
}
ADVICE = {
    "timestamp": "move the time to the end of the prompt, or round it to the day",
    "random-id": "send the ID as metadata or a header, not in the prompt",
    "tool-order": "sort tools by name before sending",
    "key-order": "serialise with sorted keys",
    "tools-changed": "keep the tool list fixed during a conversation",
    "system-changed": "keep the system prompt fixed and append new instructions as messages",
    "history-edited": "append to the conversation instead of rewriting earlier messages",
    "cache-salt": "use the same cache_salt for requests that may share a cache",
    "no-breakpoint": "add cache_control to the last block that stays the same",
    "breakpoint-on-changing-block": "move cache_control to the last block that stays the same",
    "breakpoint-too-far": f"add a cache_control at most {LOOKBACK - 1} blocks after the cached one",
}


@dataclass(frozen=True)
class Block:
    kind: str  # "tool", "system" or "message"
    label: str
    text: str  # what the model would read
    value: object  # the parsed JSON behind the text
    breakpoint: bool = False


@dataclass(frozen=True)
class Finding:
    rule: str
    where: str
    detail: str = ""


def render_tool(tool: dict, engine: str) -> str:
    if engine == "vllm" and isinstance(tool.get("function"), dict):
        # vLLM parses these fields and writes them in its own order. Inside `parameters` it keeps
        # the order you sent.
        f = tool["function"]
        fields = {k: f[k] for k in ("name", "description", "parameters", "strict") if k in f}
        tool = {"type": "function", "function": fields}
    return json.dumps(tool, ensure_ascii=False)


def blocks_of(request: dict, engine: str) -> list[Block]:
    """The prompt in the order the cache sees it, one entry per block."""

    def content_blocks(kind: str, label: str, content) -> list[Block]:
        parts = content if isinstance(content, list) else [content]
        out = []
        for i, part in enumerate(parts):
            marked = isinstance(part, dict) and "cache_control" in part
            if marked:  # the marker itself is not part of the prompt
                part = {k: v for k, v in part.items() if k != "cache_control"}
            is_text = isinstance(part, dict) and part.get("type") == "text"
            value = part["text"] if is_text else part
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            name = f"{label}[{i}]" if len(parts) > 1 else label
            out.append(Block(kind, name, text, value, marked))
        return out

    tools = []
    for tool in request.get("tools") or []:
        clean = {k: v for k, v in tool.items() if k != "cache_control"}
        name = (tool.get("function") or tool).get("name", "?")
        text = render_tool(clean, engine)
        tools.append(Block("tool", f"tool {name}", text, clean, "cache_control" in tool))

    system = content_blocks("system", "system", request["system"]) if "system" in request else []
    messages = []
    for i, message in enumerate(request.get("messages", [])):
        role = message["role"]
        if role == "system" and i == 0:
            system += content_blocks("system", "system", message["content"])
            continue
        extra = {k: v for k, v in message.items() if k not in ("role", "content")}
        body = message.get("content") if message.get("content") is not None else ""
        messages += content_blocks("message", f"message {i} ({role})", body)
        if extra:
            messages += content_blocks("message", f"message {i} ({role})", extra)

    # Anthropic documents tools, system, messages. With vLLM the chat template decides; this follows
    # the Qwen and Hermes style, which writes the tools at the end of the system message.
    out = [*tools, *system, *messages] if engine == "anthropic" else [*system, *tools, *messages]
    if request.get("cache_control") and out:  # automatic caching marks the last block
        last = out[-1]
        out[-1] = Block(last.kind, last.label, last.text, last.value, True)
    return out


def tokens(chars: int) -> int:
    return chars // CHARS_PER_TOKEN


def shared_blocks(before: list[Block], now: list[Block]) -> int:
    count = 0
    for a, b in zip(before, now, strict=False):
        if (a.kind, a.text) != (b.kind, b.text):
            break
        count += 1
    return count


def shared_chars(before: list[Block], now: list[Block]) -> int:
    count = shared_blocks(before, now)
    chars = sum(len(b.text) for b in now[:count])
    if count < min(len(before), len(now)):
        chars += len(os.path.commonprefix([before[count].text, now[count].text]))
    return chars


def reusable(before: dict, now: dict, engine: str, block_size: int, min_tokens: int) -> int:
    """Estimated prompt tokens the second request can take from the first one's cache."""
    a, b = blocks_of(before, engine), blocks_of(now, engine)
    if engine == "vllm":
        if before.get("cache_salt") != now.get("cache_salt"):
            return 0
        prompt = tokens(sum(len(x.text) for x in b))
        # Only full blocks are cached, and the last prompt token is always computed again.
        usable = min(tokens(shared_chars(a, b)), max(0, prompt - 1))
        return usable // block_size * block_size

    same = shared_blocks(a, b)
    written = {i for i, block in enumerate(a[:same]) if block.breakpoint}
    best = 0
    for i, block in enumerate(b):
        if block.breakpoint:
            hits = [j for j in written if i - LOOKBACK < j <= i]
            best = max(best, *(sum(len(x.text) for x in b[: j + 1]) for j in hits), 0)
    return tokens(best) if tokens(best) >= min_tokens else 0


def volatile_at(before: str, now: str) -> Finding | None:
    """Name the kind of value that sits where two texts first differ."""
    at = len(os.path.commonprefix([before, now]))
    for rule, pattern in VOLATILE.items():
        old = next((m for m in pattern.finditer(before) if m.start() <= at <= m.end()), None)
        new = next((m for m in pattern.finditer(now) if m.start() <= at <= m.end()), None)
        if old and new:
            return Finding(rule, "", f"{old.group()} -> {new.group()}")
    return None


def embedded_json(text: str):
    """The JSON object inside a text, if there is one."""
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start : end + 1]) if start >= 0 else None
    except ValueError:
        return None


def explain(before: dict, now: dict, engine: str) -> Finding | None:
    """Why the second prompt stops matching the first, or None if it simply continues it."""
    if engine == "vllm" and before.get("cache_salt") != now.get("cache_salt"):
        return Finding("cache-salt", "request", "a different salt never shares blocks")
    a, b = blocks_of(before, engine), blocks_of(now, engine)
    i = shared_blocks(a, b)
    marks = [j for j, block in enumerate(b) if block.breakpoint]
    if i in (len(a), len(b)) or (marks and i > marks[-1]):
        return None  # nothing changed, or only things after the last cached block did
    old, new = a[i], b[i]

    if "tool" in (old.kind, new.kind):
        old_tools = [x for x in a if x.kind == "tool"]
        new_tools = [x for x in b if x.kind == "tool"]
        if sorted(x.label for x in old_tools) != sorted(x.label for x in new_tools):
            return Finding("tools-changed", new.label, "a tool was added or removed")
        if old.label != new.label:
            return Finding("tool-order", new.label, f"{old.label} was here before")
    if isinstance(old.value, dict) and old.value == new.value:
        return Finding("key-order", new.label, "same JSON, keys in another order")
    if found := volatile_at(old.text, new.text):
        return Finding(found.rule, new.label, found.detail)
    parsed = embedded_json(old.text)
    if parsed is not None and parsed == embedded_json(new.text):
        return Finding("key-order", new.label, "same JSON, keys in another order")
    if new.kind == "tool":
        return Finding("tools-changed", new.label, "the definition is different")
    if new.kind == "system":
        return Finding("system-changed", new.label)
    if i == len(a) - 1:
        return None  # only the last message differs: a new question on the same prefix
    return Finding("history-edited", new.label)


def breakpoint_finding(before: dict, now: dict, min_tokens: int) -> Finding | None:
    """Anthropic only: a stable prefix exists, but no cache entry was written at its end."""
    a, b = blocks_of(before, "anthropic"), blocks_of(now, "anthropic")
    same = shared_blocks(a, b)
    if tokens(sum(len(x.text) for x in b[:same])) < min_tokens:
        return None
    if not any(x.breakpoint for x in b):
        return Finding("no-breakpoint", "request")
    if reusable(before, now, "anthropic", 1, min_tokens):
        return None
    last = max(i for i, x in enumerate(b) if x.breakpoint)
    entries = [
        i
        for i in range(same)
        if a[i].breakpoint and tokens(sum(len(x.text) for x in b[: i + 1])) >= min_tokens
    ]
    if entries and last - entries[-1] >= LOOKBACK:
        return Finding("breakpoint-too-far", b[last].label, f"{last - entries[-1]} blocks later")
    return Finding("breakpoint-on-changing-block", b[last].label)


def sort_keys(value):
    if isinstance(value, dict):
        return {k: sort_keys(value[k]) for k in sorted(value)}
    return [sort_keys(v) for v in value] if isinstance(value, list) else value


def stabilise(text: str) -> str:
    for rule, pattern in VOLATILE.items():
        text = pattern.sub(f"<{rule}>", text)
    parsed = embedded_json(text)
    if isinstance(parsed, dict):
        start, end = text.find("{"), text.rfind("}")
        text = text[:start] + json.dumps(sort_keys(parsed)) + text[end + 1 :]
    return text


def fixed(request: dict) -> dict:
    """The same request with every fixable problem removed, to estimate what fixing is worth."""

    def walk(value):
        if isinstance(value, str):
            return stabilise(value)
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        return [walk(v) for v in value] if isinstance(value, list) else value

    out = walk(request)
    out.pop("cache_salt", None)
    tools = [sort_keys(t) for t in out.get("tools") or []]
    out["tools"] = sorted(tools, key=lambda t: (t.get("function") or t).get("name", ""))
    return out


def reusable_after_fixes(before, now, engine, block_size, min_tokens) -> int:
    a, b = fixed(before), fixed(now)
    if engine == "vllm":
        return reusable(a, b, engine, block_size, min_tokens)
    # Assume a breakpoint at the end of the shared blocks.
    blocks = blocks_of(b, engine)
    count = tokens(sum(len(x.text) for x in blocks[: shared_blocks(blocks_of(a, engine), blocks)]))
    return count if count >= min_tokens else 0


def lint(requests: list[dict], engine: str, block_size: int = 64, min_tokens: int = 1024) -> dict:
    sent = [blocks_of(r, engine) for r in requests]
    repaired = [blocks_of(fixed(r), engine) for r in requests]
    rows = []
    for n, now in enumerate(requests[1:], start=1):
        earlier = range(n - 1, -1, -1)  # the most recent first, so that it wins a tie
        # A request with another salt matters only if no earlier one has the same salt.
        same_salt = [i for i in earlier if requests[i].get("cache_salt") == now.get("cache_salt")]
        closest = max(
            same_salt or earlier,
            key=lambda i: (
                shared_chars(repaired[i], repaired[n]),
                shared_chars(sent[i], sent[n]),
            ),
        )
        before = requests[closest]
        findings = [explain(before, now, engine)]
        if engine == "anthropic":
            findings.append(breakpoint_finding(before, now, min_tokens))
        rows.append(
            {
                "request": n + 1,
                "prompt": tokens(sum(len(b.text) for b in sent[n])),
                "now": max(reusable(r, now, engine, block_size, min_tokens) for r in requests[:n]),
                "fixed": reusable_after_fixes(before, now, engine, block_size, min_tokens),
                "findings": [f for f in findings if f],
            }
        )
    total = sum(r["prompt"] for r in rows) or 1
    return {
        "rows": rows,
        "now_percent": round(100 * sum(r["now"] for r in rows) / total),
        "fixed_percent": round(100 * sum(r["fixed"] for r in rows) / total),
    }


def print_result(result: dict) -> None:
    for row in result["rows"]:
        print(
            f"request {row['request']}: about {row['prompt']:,} prompt tokens, "
            f"{row['now']:,} reusable now, {row['fixed']:,} after fixes"
        )
        for f in row["findings"]:
            print(f"  [{f.rule}] {f.where}" + (f": {f.detail}" if f.detail else ""))
            print(f"      {ADVICE[f.rule]}")
    print(f"reusable now {result['now_percent']}%, after fixes {result['fixed_percent']}%")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--engine", choices=["vllm", "anthropic"], default="vllm")
    parser.add_argument("--block-size", type=int, default=64, help="vLLM: 64 since 0.34")
    parser.add_argument("--min-tokens", type=int, default=1024, help="Anthropic: 512 to 4096")
    args = parser.parse_args(argv)
    requests = [json.loads(x) for x in args.file.read_text("utf-8").splitlines() if x.strip()]
    result = lint(requests, args.engine, args.block_size, args.min_tokens)
    print_result(result)
    return 1 if any(row["findings"] for row in result["rows"]) else 0


if __name__ == "__main__":
    sys.exit(main())
