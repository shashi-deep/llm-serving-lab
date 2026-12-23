# Continuous batching simulator

With static batching, a server fills a batch and cannot take new work until the longest answer in it
is finished. With continuous batching it picks the batch again at every step, so a free slot is
refilled at once. That fixes one problem and creates another: a new prompt now runs in the same step
as other people's half-finished answers, and a long prompt makes all of them pause.

This simulator shows both effects. It runs no model. The step costs are round numbers I chose, not
measurements of a GPU, so read the comparisons and not the milliseconds.

## Run it

```
uv run python batching.py demo
uv run python batching.py sweep
uv run pytest
```

## A case small enough to check by hand

Three requests with 10-token prompts want 4, 1 and 2 tokens. There are two slots.

```
Three requests, two slots. Each step: 10 ms + 1 per prompt token + 1 per sequence.

Static batching
  start   end  A           B           C
      0    30  prompt 10   prompt 10   .
     30    42  token       .           .
     42    54  token       .           .
     54    66  token       .           .
     66    86  .           .           prompt 10
     86    97  .           .           token

Continuous batching
  start   end  A           B           C
      0    30  prompt 10   prompt 10   .
     30    51  token       .           prompt 10
     51    63  token       .           token
     63    74  token       .           .
```

C finishes at 63 instead of 97. A pays for it: its second token takes 21 ms instead of 12, because
C's prompt is in the same step, and it finishes at 74 instead of 66.

## A larger random workload

400 requests at 6 per second, 32 slots, times in ms:

```
                  tok/s  ttft p50  ttft p95   itl p50   itl p99  done p95    wasted
static              508     28032     52531        11        11     53796        75%
continuous          900       125       810         8       219      6883         0%
```

The requests ask for about 900 tokens per second. Static batching manages 508, so its queue grows for
as long as the test runs. 75% of its decode slots were held by requests that had already finished.
But look at `itl p99`, the slowest gaps between tokens: 11 ms for static, 219 ms for continuous.

## Limiting the damage with a token budget

vLLM limits how many tokens one step may process (`max_num_batched_tokens`). It schedules running
answers first and cuts long prompts into chunks that fit in what is left. The simulator does the same:

```
budget            tok/s  ttft p50  ttft p95   itl p50   itl p99  done p95
64                  805      5305      8804        12        13     11408
128                 897       516      1746        19        20      7229
256                 899       241      1066         9        33      6860
512                 899       171       878         8        59      6851
2048                900       128       738         8       211      6873
8192                900       125       810         8       219      6883
no limit            900       125       810         8       219      6883
```

A budget of 256 cuts the slow gaps from 219 to 33 ms and costs about 250 ms of p95 time to first
token. A budget of 64 is too small: prompts queue up and throughput falls.

## How it is checked

- Three small cases, including one with a budget of 6 tokens, were worked out by hand and are written
  out step by step in the tests.
- A single request must match the closed formula.
- On random workloads, no token is lost, no step exceeds the slots or the budget, and no gap is longer
  than the budget allows.

## Limits

- Step time is a straight line in tokens. On a real GPU, prompt work is limited by compute and
  generation by memory bandwidth, and both have flat spots and cliffs.
- KV cache memory is unlimited here, so there is no preemption. There is no prefix cache either.
- Static batching pads finished requests but not short prompts.

## Sources

- [vLLM optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization.html), section on
  chunked prefill, for the order of scheduling and the effect of the budget
- [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) introduced scheduling at every step
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) describes the pauses caused by prompts and the
  chunking that limits them
