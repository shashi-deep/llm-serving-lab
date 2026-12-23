# Model gateway

A gateway for several OpenAI-compatible servers that retries a streamed answer only while that is safe, and
reports in the stream when it is not. Once the user has read part of an answer, starting again on another
server would show two answers joined together. If the server fails at that point, many proxies just close
the connection, and the incomplete answer looks complete.

## Run it

```
uv run python demo.py
uv run pytest
uv run python gateway.py --backend http://gpu-1:8000/v1 --backend http://gpu-2:8000/v1
```

## Results

The demo starts fake backends on local ports and breaks the first one in different ways. "Simple proxy" is a
minimal proxy in `fakes.py`, written for this comparison, with three tries and a byte copy.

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

1. Nothing is sent to the client until there is text. Many servers first send an event with only a role. The
   gateway holds that back, so a server that fails right after it can still be replaced.
2. After the first text there is no retry. The client gets an error event and no `[DONE]`.
3. A stream must end with `[DONE]`. A clean end of the HTTP response is not enough.
4. There are separate timeouts for the first text, for silence between events, and for whole answers that
   are not streamed.
5. Each request earns 0.2 of a retry, with 5 in reserve. With the circuit breaker disabled, 100 requests
   against two failing backends made 124 calls instead of 200.
6. After 3 failures in a row a backend gets no traffic for 10 seconds, then one test request. This circuit
   breaker is why the demo shows 6 calls.
7. Only 429, 500, 502, 503, 504, timeouts and lost connections are retried. A 400 goes back unchanged,
   because it would fail everywhere.
8. If the client leaves, the backend request is cancelled, so it does not go on using a GPU slot. aiohttp has
   this off by default (`handler_cancellation`).

The tests cover each of these. Removing the `[DONE]` check, the single test request or the retry budget makes a
test fail.

## Limits

- Only `/v1/chat/completions` is served. There is no authentication, rate limit, metrics or health check.
- Backends are used in order, as main and standby. There is no load balancing.
- Breaker and budget live in one process. Two gateways would not share them.
- A 429 counts as a failure and its `Retry-After` header is ignored.
- It was tested only with the fake backends in this folder.

## Sources and other tools

- [Handling Overload](https://sre.google/sre-book/handling-overload/) in the Google SRE book, on retry
  budgets, and [gRPC retry throttling](https://github.com/grpc/proposal/blob/master/A6-client-retries.md)
- [aiohttp: web handler cancellation](https://docs.aiohttp.org/en/stable/web_advanced.html)
- [LiteLLM](https://github.com/BerriAI/litellm) and [Envoy AI Gateway](https://github.com/envoyproxy/ai-gateway)
  are full gateways. LiteLLM has a `MidStreamFallbackError` that carries the text generated so far.
