# LLM load tester

Load tests any OpenAI-compatible streaming endpoint on a schedule that is fixed before the test starts, so a
slow server cannot slow the test down. Many load tests keep a fixed number of workers, and each worker waits
for its answer before it sends the next request. When the server slows down, so does the test, and the
queue that users would wait in never shows up in the results. This is known as coordinated omission.

## Run it

```
uv run python demo.py
uv run pytest
uv run python loadtest.py --url http://localhost:8000/v1 --model NAME --rate 2 --requests 40
```

## Results

The demo tests the same overloaded fake server in three ways:

```
Fake server: 4 slots, about 8.7 requests per second at most.
Users send 12 per second. Target: first token within 500 ms.

                           p95 TTFT, ms                    finished    met
test                       from send    from schedule       per second  target
closed loop, 4 workers           117              117             8.55    100%
open loop, 4 connections         123             3074             8.45     10%
open loop, no cap               3020             3022              8.5     10%
```

The first row says that every user got a first token in time. At 12 requests per second, 10% did. In the
second row the schedule is right, but the clock starts only when a connection is free, so the wait inside
the client is lost. `loadtest.py` reports both numbers.

A closed loop is the right test for a fixed number of clients, such as a batch job.

## Metrics

- TTFT is the time to first token, from when the request was due and from when it was sent. A first event
  that carries only a role does not count as a token.
- TPOT is the average time per token after the first, one value per request.
- ITL is the gap between chunks, over all requests together.
- Goodput is the number of requests per second that met both the TTFT and the TPOT target. Failures count as
  missed.
- Late sends show how far the tester itself fell behind its schedule.

A stream that ends without `[DONE]` is a failure. By default the aiohttp client queues silently above 100
connections, which would hide a queue in the same way, so that limit is switched off.

## Checked against known delays

In CI the tester runs against [llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim), a
simulator that imitates a vLLM server's API and timing without running a model. It is set to 200 ms
for the first token, 20 ms per token and 4 requests at a time. These are simulated delays, in ms:

```
Simulator: 200 ms to first token, 20 ms per token, 6.7 requests/s at most
run                         TTFT p50  TTFT p95  TPOT p50   req/s
light load, 2 per second       202.5     203.9      20.3    1.98
closed loop, 4 workers         201.6     203.2      20.4    6.55
open loop, 12 per second      3393.0    5853.0      20.5     6.4
```

## One run against a local model

The run sent 20 requests at 0.5 per second, 64 tokens each, to Ministral 3 3B in LM Studio on a desktop GPU.
Other jobs were using the same model at the time, so the numbers describe a busy shared machine and not
the model:

| | p50 | p95 |
| --- | --- | --- |
| TTFT | 54.4 s | 95.6 s |
| TPOT | 223 ms | 321 ms |
| ITL | 94 ms | 920 ms |

No request met the 500 ms target. The first request waited 30 seconds, although the test had sent nothing
before it. The median ITL is less than half the TPOT. The server often sent two chunks almost together, and
those near-zero gaps pull the ITL median down. TPOT is not affected.

## Limits

- One process and one prompt per run. It does not model prompt lengths or conversations.
- Times are measured at the client, so they include the network.
- If the server does not report token usage, chunks are counted instead.

## Sources and other tools

- Gil Tene described coordinated omission. The [wrk2](https://github.com/giltene/wrk2) README explains it.
- [`vllm bench serve`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) also has
  arrival rates and goodput, and is the better choice for benchmarking vLLM. With `--max-concurrency` its
  TTFT starts when the request is sent, and it reports the client-side wait as a separate number.
- [results/](results/) has the full report of the local run and its first three recorded streams.
