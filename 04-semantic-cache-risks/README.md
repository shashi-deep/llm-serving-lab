# Semantic cache risks

Measures how often a semantic cache returns the wrong answer at each similarity threshold. Such a cache
answers a new question with a stored answer if the two questions have similar embeddings. "How much is 100
US dollars in euros?" and "How much is 100 euros in US dollars?" are almost identical to an embedding
model, so the user gets the wrong answer and no error is raised.

## Run it

```
uv run python demo.py
uv run pytest
```

No model is needed. The embeddings are in the repository. They were made with `nomic-embed-text-v1.5` on a
local machine.

## The question set

The set has 40 questions that are already in the cache and 180 new ones that are sent to it:

- 80 paraphrases, where the cached answer is right
- 80 look-alikes, where one detail differs and the cached answer is wrong
- 20 questions about something else

All questions are invented for this test and are in [questions.txt](questions.txt), with the kind of change
next to each look-alike. Each question was given its label when it was written. The labels were not checked
by independent annotators.

## Results

```
The closest look-alikes. A cache would answer the second question with the first.

0.996  Which train goes from Munich to Berlin in the morning?
       Which train goes from Berlin to Munich in the morning?
0.991  What happens to my data after I delete my account?
       What happens to my account after I delete my data?
0.988  How much is 100 US dollars in euros?
       How much is 100 euros in US dollars?
0.988  How do I convert a string to an integer in Python?
       How do I convert an integer to a string in Python?

Similarity to the closest cached question

kind        questions  median  highest
same               80   0.852    0.980
swap                9   0.987    0.996
negation            6   0.954    0.972
scope              13   0.931    0.967
number             11   0.917    0.952
opposite           16   0.903    0.970
object             25   0.879    0.976
unrelated          20   0.555    0.636

Of 80 paraphrases (should hit) and 100 other questions (should not)

           threshold only                with the detail check
threshold  right  wrong  wrong/hits      right  wrong  wrong/hits
0.70        78     79        50%          64     39        38%
0.75        75     78        51%          61     39        39%
0.80        66     76        54%          56     37        40%
0.85        42     71        63%          33     35        51%
0.90        20     47        70%          17     23        57%
0.95         4     22        85%           3     12        80%
0.98         0      5       100%           0      4       100%

Real traffic has fewer look-alikes. If they were 5% of questions and paraphrases 50%,
a threshold of 0.80 would still make 10% of cache hits wrong.
```

Look-alikes were closer to the cached question than paraphrases were. A higher threshold does not help on
this set, because it removes right answers faster than wrong ones.

Two published defaults are inside this range: 0.8 in GPTCache, and a distance of 0.1 in RedisVL, which
is a similarity of 0.9. Their embedding models differ, so these rows are not a test of either one.

Nearly half of the new questions are look-alikes, which is far more than normal traffic would contain. The
last lines of the output estimate a milder mix.

## The detail check

`details_agree` compares the two texts after a match. It refuses the hit if the numbers differ, if
only one has a negation, if they use opposite words such as enable and disable, if one name was
replaced by another, or if "from X to Y" was turned around.

At 0.80 it cuts wrong hits from 76 to 37 and loses 10 of 66 right ones, so 40% of the remaining hits are
still wrong. It cannot see that "backups taken" and "backups tested" are different questions.

An exact-match cache or a prefix cache cannot return another question's answer, so either is a safer first
step. A semantic cache suits topics where a near miss does no harm.

## Limits

- The set is deliberately difficult. The look-alikes change few words and the paraphrases change many,
  which is the hard case for embeddings.
- The questions, their labels and the detail check have the same author. The word list of the check was
  written with this question set in view, so it may do worse on unseen questions.
- Only one embedding model was tested, and it is a small one. A model trained to spot paraphrases may
  separate the two groups better.
- The check works for English only.

## Sources

- [vCache](https://arxiv.org/abs/2502.03771) reports the same overlap on larger sets and learns a
  threshold for each cached prompt instead of using one for all
- Defaults: [GPTCache config](https://github.com/zilliztech/GPTCache/blob/main/gptcache/config.py),
  [RedisVL semantic cache](https://github.com/redis/redis-vl-python/blob/main/redisvl/extensions/cache/llm/semantic.py)
- [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) and its
  `search_query:` prefix
