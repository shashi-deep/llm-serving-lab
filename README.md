# LLM serving lab

Six small projects about running LLM servers: load, batching, caching, routing and memory. Each one takes
a single problem, shows it, and shows a fix or a way to measure it.

No model was served with vLLM for any of this, so no result here is a benchmark of it. The projects use
calculations, small simulators and fake servers, and say so. Where possible they are checked against
something from outside this repo: logs that vLLM users posted, or an open-source simulator.

| Project | Problem | Result |
| --- | --- | --- |
| [01 Load tester](01-llm-load-tester/) | A load test that waits for answers hides the queue | Same overloaded fake server: p95 time to first token is 117 ms in a closed loop, 3,074 ms when measured from the schedule |
| [02 Batching simulator](02-continuous-batching-simulator/) | Long prompts make other people's answers pause | In the simulation, a 256-token budget cuts the p99 gap between tokens from 219 to 33 ms |
| [03 Prompt cache linter](03-prompt-cache-linter/) | One changed character stops prompt reuse, silently | Finds the cause; estimates are within 6 points of a simulated cache that uses real tokens |
| [04 Semantic cache risks](04-semantic-cache-risks/) | Similar questions get each other's answers | At a threshold of 0.80, 76 of 142 cache hits were wrong on a deliberately hard question set |
| [05 Model gateway](05-model-gateway/) | Half an answer can look like a whole one | Retries only before the first text; 100 requests in a full outage make 6 backend calls, not 300 |
| [06 KV cache calculator](06-kv-cache-calculator/) | Shortcuts get the memory per request wrong by 2x to 8x | Matches the token count in 28 of 28 vLLM startup logs from public issues |

## Run it

You need [uv](https://docs.astral.sh/uv/). No GPU, model or API key is needed.

```
git clone https://github.com/shashi-deep/llm-serving-lab
cd llm-serving-lab
uv sync
cd 05-model-gateway
uv run python demo.py
uv run pytest
```

The commands for each project are in its README. Every demo takes less than a minute.

CI runs all tests and demos. Two more jobs start
[llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim) in a container and check projects 01
and 03 against it.
