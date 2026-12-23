# LLM load tester

Many load tests keep a fixed number of workers, and each worker waits for its answer before it sends
the next request. When the server slows down, the test slows down with it, so the queue that real users
would sit in never shows up in the results. This is known as coordinated omission.

This tester sends requests on a schedule that is fixed before the test starts. It works with any
OpenAI-compatible streaming endpoint.

## Run it

```
uv run python demo.py
uv run pytest
uv run python loadtest.py --url http://localhost:8000/v1 --model NAME --rate 2 --requests 40
```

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

The first row says every user got a first token in time. At 12 requests per second, 10% did. The
second row shows a quieter version of the mistake: the schedule is right, but the clock starts only
when a connection is free, so the wait inside the client is lost. `loadtest.py` reports both numbers.

A closed loop is still the right test if you really have a fixed number of clients, such as a batch job.

## What it reports

- **TTFT**: time to first token, from when the request was due and from when it was sent. A first event
  that carries only a role does not count as a token.
- **TPOT**: average time per token after the first, one value per request.
- **ITL**: the gaps between chunks, all requests together.
- **Goodput**: requests per second that met both the TTFT and the TPOT target. Failures count as missed.
- **Late sends**: how far the tester itself fell behind its schedule.

A stream that ends without `[DONE]` is a failure. The aiohttp client queues silently above 100
connections by default, which would bring the same problem back, so that limit is switched off.

## Checked against known delays

In CI the tester runs against [llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim), a
simulator that imitates a vLLM server's API and timing without running a model. It was set to 200 ms
for the first token, 20 ms per token and 4 requests at a time. These are simulated delays, in ms:

```
Simulator: 200 ms to first token, 20 ms per token, 6.7 requests/s at most
run                         TTFT p50  TTFT p95  TPOT p50   req/s
light load, 2 per second       202.5     203.9      20.3    1.98
closed loop, 4 workers         201.6     203.2      20.4    6.55
open loop, 12 per second      3393.0    5853.0      20.5     6.4
```

## One run against a real model

20 requests at 0.5 per second, 64 tokens each, to Ministral 3 3B in LM Studio on my PC. Other jobs were
using the same model at the time, so this describes a busy shared machine and not the model:

| | p50 | p95 |
| --- | --- | --- |
| TTFT | 54.4 s | 95.6 s |
| TPOT | 223 ms | 321 ms |
| ITL | 94 ms | 920 ms |

No request met the 500 ms target. The first one waited 30 seconds although nothing of mine was ahead of
it. The run did show one useful thing: the median ITL is less than half the TPOT. The server often sent
two chunks almost together, and those near-zero gaps pull the ITL median down. TPOT is not affected.

## Limits

- One process and one prompt per run. It does not model prompt lengths or conversations.
- Times are measured at the client, so they include the network.
- If the server does not report token usage, chunks are counted instead.

## Sources and other tools

- Gil Tene described coordinated omission; [wrk2](https://github.com/giltene/wrk2) explains it well
- [`vllm bench serve`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) has
  arrival rates and goodput too, and is the better choice for real work. With `--max-concurrency` its
  TTFT starts when the request is sent, and it reports the client-side wait as a separate number.
- Raw numbers: [results/](results/) has the full report and the first three recorded streams
