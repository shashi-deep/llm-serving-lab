# KV cache calculator

Computes how many requests fit in a server's KV cache from a model's `config.json`. An LLM server can only
run as many requests at once as that cache can hold. Two common shortcuts get the number wrong by 2x to 8x:
ignoring grouped-query attention, and computing `head_dim` as `hidden_size / num_attention_heads` when the
config sets it to something else.

The output is the bytes per token, the tokens that fit, and the number of requests of a given length that fit
at the same time. No GPU is needed.

## Run it

```
uv run python kvcalc.py demo
uv run python kvcalc.py calc configs/qwen3-32b.json --tp 2 --kv-gib 18.62 --max-len 40960
uv run pytest
```

## Results

The first part of the demo shows the two mistakes:

```
KiB of KV cache per token, 16-bit, one GPU

config                    ignore GQA   ignore head_dim      correct
llama-3.1-8b                512 (4.0x)       128 (1.0x)          128
qwen3-0.6b                  224 (2.0x)        56 (0.5x)          112
qwen3-8b                    576 (4.0x)       144 (1.0x)          144
qwen3-32b                  2048 (8.0x)       160 (0.6x)          256
qwen3-30b-a3b               768 (8.0x)        48 (0.5x)           96
phi-4                       800 (4.0x)       200 (1.0x)          200
```

Ignoring grouped-query attention wastes memory. Ignoring `head_dim` promises up to twice as many requests as
really fit.

## Checked against public startup logs

No vLLM server was run for this. The second part of the demo uses startup logs that vLLM users posted in
public GitHub issues. Each log shows the memory given to the KV cache and the token count vLLM got from it.
These are 5 of the 28 rows:

```
issue  config                   tp pp kv    KV GiB   vLLM logged    predicted  match
24230  llama-3.1-8b              1  1 auto   51.37       420,832      420,816  yes
27604  llama-3.1-8b              1  1 fp8    54.32       890,000      889,968  yes
19668  llama-3.3-70b             4  1 auto   37.57       492,368      492,432  yes
22430  qwen2.5-72b               2  2 auto   19.15       250,960      250,992  yes
23979  qwen3-32b                 2  1 auto   18.62       152,528      152,528  yes
...
28 of 28 logs match, within the log's 0.01 GiB rounding
```

`kvcalc.py verify` prints all of them, and the list is in [vllm_logs.json](vllm_logs.json). It leaves out vision
models, speculative decoding, cache formats other than 16-bit and FP8, and logs that do not make clear which
model or settings produced the numbers.

The tests also compare with two published figures:

- The PagedAttention paper says 800 KB per token for OPT-13B. The calculator gives 819,200 bytes.
- Hugging Face's Llama 3.1 post lists 15.62 GB for 8B and 39.06 GB for 70B at 128k tokens. Both
  match. Its 405B figure, 123.05 GB, is exactly twice what the calculator gives. One public copy of
  that config says 16 KV heads and the other copies checked say 8, which would explain the factor of two.

## How it works

`bytes per token = layers x KV heads x head_dim x 2 x bytes per value`

- KV heads are divided by the tensor-parallel size, but never below one per GPU. Llama 3.1 8B has 8
  KV heads, so going from 8 GPUs to 16 does not shrink the cache on each one.
- Multi-head latent attention (DeepSeek V3) stores one vector of `kv_lora_rank + qk_rope_head_dim`
  values per layer, and tensor parallelism does not split it.
- Requests take whole blocks. vLLM 0.34 changed the default block from 16 tokens to 64.

## Limits

- The memory left for the KV cache is an input. The tool does not guess weights or overhead.
- Models with sliding-window layers (Gemma 3, gpt-oss) are refused, or given an upper bound with
  `--full-attention`. Configs with Mamba fields or linear-attention layers are always refused.
- The latent attention rule was checked against vLLM's source only. No usable log was found for it.
- `N requests` means N requests at full length. Most requests are shorter, so more will fit.

## Sources

- vLLM 0.35.0: [KV heads per GPU](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/model.py#L1909),
  [head size](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/transformers_utils/model_arch_config_convertor.py#L96),
  [bytes per block](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L457),
  [concurrency](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_utils.py#L1146),
  [default block size](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py#L185)
- [PagedAttention paper](https://arxiv.org/abs/2309.06180), section 3
- [Llama 3.1 on Hugging Face](https://huggingface.co/blog/llama31), KV cache table. The 405B config
  with 16 KV heads is [this copy](https://huggingface.co/hugging-quants/Meta-Llama-3.1-405B-Instruct-AWQ-INT4/blob/main/config.json).
- Each file in `configs/` keeps only the fields used here and links to the full original. Meta's and
  Google's repositories are gated, so those come from public copies.
