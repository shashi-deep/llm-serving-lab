# Model gateway

Retrying a normal HTTP request is easy. A streamed answer is different: once the user has read half a
sentence, starting again on another server would show them two answers glued together. And if the
server dies at that point, many proxies just close the connection, so half an answer looks like a
whole one.

This is a small gateway for several OpenAI-compatible servers. It retries while that is safe, and says
so in the stream when it is not.

## Run it

```
uv run python demo.py
uv run pytest
uv run python gateway.py --backend http://gpu-1:8000/v1 --backend http://gpu-2:8000/v1
```

The demo starts fake backends on local ports and breaks the first one in six ways. "Simple proxy" is a
short proxy I wrote for comparison, with three tries and a byte copy. It is not a real product.

```
first backend: returns 503
  simple proxy  upstream failed
  gateway       full answer (8 words)
first backend: accepts, never answers
  simple proxy  client gave up waiting
  gateway       full answer (8 words)
first backend: error before any text
  simple proxy  out of memory
  gateway       full answer (8 words)
first backend: connection lost after 3 words
  simple proxy  3 words, NO ERROR SHOWN
  gateway       3 words, The answer is incomplete: the connection to the backend was lost.
first backend: stops cleanly after 3 words
  simple proxy  3 words, NO ERROR SHOWN
  gateway       3 words, The answer is incomplete: the stream ended without [DONE].
first backend: goes silent after 3 words
  simple proxy  3 words, client gave up waiting
  gateway       3 words, The answer is incomplete: the backend went silent.

100 requests while every backend returns 503
  simple proxy  300 requests reached the backend
  gateway       6 requests reached the two backends
```

## How it works

1. **Nothing is sent to the client until there is text.** Many servers first send an event with only a
   role. The gateway holds that back, so a server that fails right after it can still be replaced.
2. **After the first text there is no retry.** The client gets an error event and no `[DONE]`.
3. **A stream must end with `[DONE]`.** A clean end of the HTTP response is not enough.
4. **Separate timeouts** for the first text, for silence between events, and for whole answers that are
   not streamed.
5. **Retry budget.** Each request earns 0.2 of a retry, with 5 in reserve. With the breaker disabled,
   100 requests against two dead backends made 124 calls instead of 200.
6. **Circuit breaker.** After 3 failures in a row a backend gets no traffic for 10 seconds, then one
   test request. This is why the demo above shows 6 calls.
7. **Only some errors are retried:** 429, 500, 502, 503, 504, timeouts and lost connections. A 400 goes
   back unchanged, because it would fail everywhere.
8. **If the client leaves, the backend request is cancelled**, so it does not go on using a GPU slot.
   aiohttp has this off by default (`handler_cancellation`).

The tests cover each of these. I also removed the `[DONE]` check, the single test request, the budget
and the cancellation one at a time, and a test failed each time.

## Limits

- Only `/v1/chat/completions`. No authentication, rate limits, metrics or health checks.
- Backends are used in order, as main and standby. There is no load balancing.
- Breaker and budget live in one process. Two gateways would not share them.
- A 429 counts as a failure and its `Retry-After` header is ignored.
- Tested only with the fake backends in this folder.

## Sources and other tools

- [Handling Overload](https://sre.google/sre-book/handling-overload/) in the Google SRE book, on retry
  budgets, and [gRPC retry throttling](https://github.com/grpc/proposal/blob/master/A6-client-retries.md)
- [aiohttp: web handler cancellation](https://docs.aiohttp.org/en/stable/web_advanced.html)
- [LiteLLM](https://github.com/BerriAI/litellm) and [Envoy AI Gateway](https://github.com/envoyproxy/ai-gateway)
  are full gateways. LiteLLM has a `MidStreamFallbackError` that carries the text generated so far.
