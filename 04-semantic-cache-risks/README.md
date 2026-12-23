# Semantic cache risks

A semantic cache answers a new question with a stored answer if the two questions have similar
embeddings. The trouble is that "How much is 100 US dollars in euros?" and "How much is 100 euros in
US dollars?" are almost identical to an embedding model, and the user gets the wrong answer with no
error anywhere.

This measures how often that happens at each similarity threshold, on a small labelled question set.

## Run it

```
uv run python demo.py
uv run pytest
```

No model is needed. The embeddings are in the repo. They come from `nomic-embed-text-v1.5`, run
locally in LM Studio.

## The question set

I wrote 40 questions that are already in the cache, and 180 new ones to send to it:

- 80 paraphrases, where the cached answer is right
- 80 look-alikes, where one detail differs and the cached answer is wrong
- 20 questions about something else

All of them are in [questions.txt](questions.txt), with the kind of change next to each look-alike.

## What happened

Look-alikes were closer to the cached question than paraphrases were:

```
kind        questions  median  highest
same               80   0.852    0.980
swap                9   0.987    0.996
negation            6   0.954    0.972
scope              13   0.931    0.967
number             11   0.917    0.952
opposite           16   0.903    0.970
object             25   0.879    0.976
unrelated          20   0.555    0.636
```

So a higher threshold does not help here. It throws away right answers faster than wrong ones:

```
           threshold only                with the detail check
threshold  right  wrong  wrong/hits      right  wrong  wrong/hits
0.70        78     79        50%          64     39        38%
0.75        75     78        51%          61     39        39%
0.80        66     76        54%          56     37        40%
0.85        42     71        63%          33     35        51%
0.90        20     47        70%          17     23        57%
0.95         4     22        85%           3     12        80%
0.98         0      5       100%           0      4       100%
```

The defaults I found are inside this range: 0.8 in GPTCache, and a distance of 0.1 in RedisVL, which
is a similarity of 0.9. Their embedding models differ, so these rows are not a test of either one.

Nearly half of my new questions are traps, which real traffic is not. The demo also does the sum for a
milder mix: with 5% look-alikes and 50% paraphrases, a threshold of 0.80 would make 10% of hits wrong.

## The detail check

`details_agree` compares the two texts after a match. It refuses the hit if the numbers differ, if
only one has a negation, if they use opposite words such as enable and disable, if one name was
replaced by another, or if "from X to Y" was turned around.

At 0.80 it cuts wrong hits from 76 to 37 and loses 10 of 66 right ones. That is better but not safe.
It cannot see that "backups taken" and "backups tested" are different questions.

What I take from this: use an exact-match cache or a prefix cache first, since neither can return
another question's answer. Keep a semantic cache for topics where a near miss does no harm.

## Limits

- I wrote the questions, the look-alikes and the check. The look-alikes change few words and the
  paraphrases change many, which is the hard case for embeddings.
- One small embedding model. A model trained to spot paraphrases may separate the two groups better.
- 180 questions are enough to show the effect, not to give precise rates.
- The check is English only, and its word list was written with this question set in view.

## Sources

- [vCache](https://arxiv.org/abs/2502.03771) reports the same overlap on larger sets and learns a
  threshold for each cached prompt instead of using one for all
- Defaults: [GPTCache config](https://github.com/zilliztech/GPTCache/blob/main/gptcache/config.py),
  [RedisVL semantic cache](https://github.com/redis/redis-vl-python/blob/main/redisvl/extensions/cache/llm/semantic.py)
- [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) and its
  `search_query:` prefix
