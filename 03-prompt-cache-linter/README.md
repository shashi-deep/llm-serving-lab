# Prompt cache linter

LLM servers can skip work on a prompt if its beginning matches an earlier one. One changed character
near the top ends the match, and the server then processes the whole prompt again. Nothing fails, so
it only shows up as slow first tokens or a higher bill.

This tool reads the requests you sent, finds the first place where each one stops matching, names the
cause, and estimates how many tokens could be reused.

## Run it

```
uv run python demo.py
uv run python cachelint.py examples/schema-keys.jsonl
uv run python cachelint.py examples/breakpoint.jsonl --engine anthropic
uv run pytest
```

The input has one request body per line. The exit status is 1 if anything was found, for use in CI.

The demo sends the same invented five-turn conversation in nine ways:

```
5 requests each                        reusable  after fixes  found
vllm: nothing wrong                         97%          97%  -
vllm: time at the top of the prompt          0%          96%  timestamp
vllm: request ID at the top                  0%          96%  random-id
vllm: tools in random order                 61%          97%  tool-order
vllm: schema keys in random order           60%          97%  key-order
vllm: oldest messages dropped               96%          96%  history-edited
anthropic: breakpoint after the time         0%          99%  breakpoint-on-changing-block, timestamp
anthropic: breakpoint before the time       97%          99%  -
anthropic: tools in random order             0%          99%  tool-order
```

Dropping old messages costs almost nothing here because most of this prompt is instructions.

A finding looks like this:

```
request 2: about 1,340 prompt tokens, 0 reusable now, 1,326 after fixes
  [timestamp] system[1]: 2026-01-05T09:00:12Z -> 2026-01-05T09:01:12Z
      move the time to the end of the prompt, or round it to the day
  [breakpoint-on-changing-block] system[1]
      move cache_control to the last block that stays the same
```

## Checked against real tokens

The linter guesses 4 characters per token. To see if that is good enough, CI sends the six vLLM cases to
two containers. vLLM's render service applies the real Qwen2.5 chat template and tokenizer, and loads no
model weights. [llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim) keeps a simulated
prefix cache over those tokens and reports how many were cached:

```
5 requests each                          linter  simulated cache
vllm: nothing wrong                         97%              96%
vllm: time at the top of the prompt          0%               0%
vllm: request ID at the top                  0%               0%
vllm: tools in random order                 61%              55%
vllm: schema keys in random order           60%              57%
vllm: oldest messages dropped               96%              96%
```

The Anthropic cases follow the documentation only. I did not call the API.

## The rules it relies on

- vLLM 0.35 caches only full blocks, 64 tokens by default. Each block's hash includes the one before it.
- The last prompt token is always computed again, so a repeated prompt never reaches 100%.
- vLLM writes tool fields in its own order, but keys inside `parameters` keep the order you sent.
- Anthropic's order is tools, system, messages. A change in one invalidates everything after it.
- Anthropic writes an entry only where you put `cache_control`, and a later request looks back at most 20
  blocks to find it.
- Anthropic's minimum prompt is 512 to 4,096 tokens, depending on the model.

## Limits

- With vLLM the chat template decides where tools go. The linter assumes the end of the system message,
  as Qwen does. Other templates differ, so check yours.
- It ignores time and memory: entries expire or get evicted, and a load balancer may pick another server.
- For Anthropic it does not check `tool_choice`, thinking settings or images, which also matter.

## Sources

- vLLM: [prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching.html),
  [last token](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py#L345),
  [tool fields](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/generate/base/protocol.py#L314)
- Anthropic: [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) and
  [tool use with prompt caching](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching)
