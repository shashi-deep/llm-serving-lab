# Continuous batching simulator

Simulates how an LLM server groups requests into steps, to show what continuous batching improves and what it
costs. With static batching, a server fills a batch and takes no new work until the longest answer in it is
finished. With continuous batching it chooses the batch again at every step, so a free slot is refilled at
once. A new prompt then runs in the same step as answers in progress, and a long prompt makes all of them
pause.

The simulator runs no model. The step costs are chosen round numbers, not measurements of a GPU, so the
comparisons are meaningful and the milliseconds are not.

## Run it

```
uv run python batching.py demo
uv run python batching.py sweep
uv run pytest
```

## Results

The demo starts with a case that is small enough to check step by step, then runs a random workload. In the
first case, three requests with 10-token prompts want 4, 1 and 2 tokens, and there are two slots.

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

400 random requests, 6 per second, 32 slots. Times in ms.

                  tok/s  ttft p50  ttft p95   itl p50   itl p99  done p95    wasted
static              508     28032     52531        11        11     53796        75%
continuous          900       125       810         8       219      6883         0%
```

In the first case, C finishes at 63 instead of 97. A finishes at 74 instead of 66, because C's prompt ran in
one of its steps.

The random requests ask for about 900 tokens per second. Static batching manages 508, so its queue grows for
as long as the test runs. 75% of its decode slots were held by requests that had already finished. The
slowest gaps between tokens, `itl p99`, are 11 ms for static and 219 ms for continuous batching.

## Limiting the pauses with a token budget

vLLM limits how many tokens one step may process (`max_num_batched_tokens`). It schedules running
answers first and cuts long prompts into chunks that fit in what is left. The simulator does the same:

```
Continuous batching, the same 400 requests, different token budgets per step.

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

Three small cases have expected times that follow from the cost formula, and the test comments show each
step. One of them has a budget of 6 tokens. On random workloads the tests check that no token is lost, no
step exceeds the slots or the budget, and no gap is longer than the budget allows.

## Limits

- Step time is a straight line in tokens. On a GPU, prompt work is limited by compute and generation by
  memory bandwidth, and neither is linear over the whole range.
- KV cache memory is unlimited here, so nothing is preempted. There is no prefix cache either.

## Sources

- [vLLM optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization.html), on chunked prefill
- [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) introduced scheduling at every step
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) describes the pauses and the chunking that limits them
