# llm-serving-lab

Load testing, batching, caching, routing and memory sizing for LLM servers. Each project takes one serving
problem, reproduces it with a calculation, a simulation or a fake server, and shows how to measure or fix it.

| Project | Problem | Approach | Result |
| --- | --- | --- | --- |
| [01 Load tester](01-llm-load-tester/) | A load test that waits for answers hides the queue | Sends requests on a schedule fixed in advance and measures from that schedule | p95 time to first token of an overloaded fake server is 3,074 ms; a closed-loop test reports 117 ms |
| [02 Batching simulator](02-continuous-batching-simulator/) | Long prompts make the answers of other users pause | Simulates static and continuous batching, with and without a token budget per step | A 256-token budget cuts the simulated p99 gap between tokens from 219 to 33 ms |
| [03 Prompt cache linter](03-prompt-cache-linter/) | One changed character stops prompt reuse without an error | Finds where each prompt stops matching an earlier one and names the cause | Estimates are within 6 points of a simulated cache that uses real tokens |
| [04 Semantic cache risks](04-semantic-cache-risks/) | Similar questions get each other's answers | Counts right and wrong cache hits at each similarity threshold | At a threshold of 0.80, 76 of 142 hits were wrong on a deliberately difficult question set |
| [05 Model gateway](05-model-gateway/) | A streamed answer that breaks off can look complete | Falls back only before the first text and reports later failures in the stream | 100 requests in a full outage make 6 backend calls; a simple proxy makes 300 |
| [06 KV cache calculator](06-kv-cache-calculator/) | Common shortcuts get the memory per request wrong by 2x to 8x | Computes the KV cache size from a model's `config.json` | Agrees with 28 of 28 vLLM startup logs from public issues |

## Run it

The only requirement is [uv](https://docs.astral.sh/uv/). No GPU, model or API key is needed.

```
git clone https://github.com/shashi-deep/llm-serving-lab
cd llm-serving-lab
uv sync
cd 05-model-gateway
uv run python demo.py
uv run pytest
```

The commands for each project are in its README. Every demo takes less than a minute.

## Layout

Each project folder has a README with the results, limits and sources, the code, a demo command and a `tests`
folder. `pyproject.toml` and `uv.lock` are shared.

CI has one job per project, which runs the linter, the tests and the demo. Two more jobs start
[llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim) in a container and check projects 01 and 03
against it.

## Scope and limits

- No model was served with vLLM, so no result here is a benchmark of it. The CI check of project 03 uses
  vLLM's render service, which applies the chat template and tokenizer and loads no model weights.
- The load tester results come from a fake server, plus one run against LM Studio on a desktop GPU that other
  jobs were using at the same time.
- The batching results are simulated, with chosen step costs. They show comparisons, not GPU timings.
- The semantic cache question set is deliberately difficult. Its error rates do not describe normal traffic.
- The gateway was tested only with fake backends.
- The KV cache calculator was checked against startup logs that vLLM users posted in public GitHub issues.
