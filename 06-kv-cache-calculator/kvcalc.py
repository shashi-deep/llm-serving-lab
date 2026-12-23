"""Work out KV cache memory and maximum concurrency from a model's config.json.

uv run python kvcalc.py demo                          two common mistakes, then the check below
uv run python kvcalc.py verify                        compare with 28 vLLM startup logs
uv run python kvcalc.py calc configs/qwen3-8b.json --kv-gib 20 --max-len 32768
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
GIB = 2**30
DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "auto": 2, "fp8": 1}


class Unsupported(ValueError):
    """The config describes a cache layout this calculator does not model."""


@dataclass(frozen=True)
class KVLayout:
    """What one token leaves in the cache, for the whole model."""

    layers: int
    kv_heads: int
    head_dim: int
    vectors: int = 2  # a key and a value; MLA stores one combined latent vector

    def bytes_per_token(self, dtype: str = "auto", tp: int = 1, pp: int = 1) -> int:
        """Bytes one token needs on the most loaded GPU."""
        # Same rule as vLLM: KV heads are split across tensor-parallel GPUs, but once there are
        # more GPUs than KV heads, every GPU still keeps one head.
        heads = max(1, self.kv_heads // tp)
        layers = math.ceil(self.layers / pp)
        return layers * heads * self.head_dim * self.vectors * DTYPE_BYTES[dtype]


def load(path: Path | str) -> dict:
    config = json.loads(Path(path).read_text("utf-8"))
    return config.get("text_config", config)


def layout(config: dict, *, full_attention: bool = False) -> KVLayout:
    missing = [k for k in ("num_hidden_layers", "num_attention_heads") if k not in config]
    if missing:
        raise Unsupported(f"the config has no {' or '.join(missing)}")
    if any(key.startswith(("mamba_", "ssm_")) for key in config):
        raise Unsupported("Mamba layers do not keep a plain KV cache")
    layers, heads = config["num_hidden_layers"], config["num_attention_heads"]
    if config.get("kv_lora_rank"):  # multi-head latent attention, as in DeepSeek-V2 and V3
        return KVLayout(layers, 1, config["kv_lora_rank"] + config["qk_rope_head_dim"], vectors=1)

    other = set(config.get("layer_types") or []) - {"full_attention"}
    windowed = config.get("sliding_window") and config.get("use_sliding_window", True)
    if other - {"sliding_attention"}:
        raise Unsupported(f"layer types {sorted(other)} do not keep a plain KV cache")
    if (other or windowed) and not full_attention:
        raise Unsupported(
            "some layers use sliding-window attention and keep only recent tokens; "
            "pass --full-attention for an upper bound"
        )
    # head_dim is often set explicitly and is then not hidden_size / heads.
    head_dim = config.get("head_dim") or config["hidden_size"] // heads
    return KVLayout(layers, config.get("num_key_value_heads") or heads, head_dim)


def capacity(kv_bytes: float, per_token: int, max_len: int, block: int) -> tuple[int, float]:
    """Tokens that fit, and how many requests of max_len fit, counted in whole blocks."""
    blocks = int(kv_bytes // (per_token * block))
    return blocks * block, blocks / math.ceil(max_len / block)


# --- commands ---------------------------------------------------------------------------


def verify_rows() -> list[dict]:
    """Predict each logged token count. The log rounds memory to 0.01 GiB, so allow for that."""
    rows = []
    for log in json.loads((HERE / "vllm_logs.json").read_text("utf-8"))["logs"]:
        per_token = layout(load(HERE / "configs" / f"{log['config']}.json")).bytes_per_token(
            log["kv_dtype"], log["tp"], log["pp"]
        )
        low, middle, high = (
            capacity((log["kv_gib"] + d) * GIB, per_token, log["max_len"], block=16)[0]
            for d in (-0.005, 0, 0.005)
        )
        rows.append({**log, "predicted": middle, "ok": low <= log["tokens"] <= high})
    return rows


def cmd_verify() -> int:
    rows = verify_rows()
    print("issue  config                   tp pp kv    KV GiB   vLLM logged    predicted  match")
    for r in rows:
        print(
            f"{r['issue']:<6} {r['config']:<24} {r['tp']:>2} {r['pp']:>2} {r['kv_dtype']:<5}"
            f"{r['kv_gib']:>7.2f} {r['tokens']:>13,} {r['predicted']:>12,}  "
            f"{'yes' if r['ok'] else 'NO'}"
        )
    good = sum(r["ok"] for r in rows)
    print(f"\n{good} of {len(rows)} logs match, within the log's 0.01 GiB rounding")
    return 0 if good == len(rows) else 1


def cmd_demo() -> int:
    print("KiB of KV cache per token, 16-bit, one GPU\n")
    print("config                    ignore GQA   ignore head_dim      correct")
    for name in ("llama-3.1-8b", "qwen3-0.6b", "qwen3-8b", "qwen3-32b", "qwen3-30b-a3b", "phi-4"):
        config = load(HERE / "configs" / f"{name}.json")
        right = layout(config)
        no_gqa = KVLayout(right.layers, config["num_attention_heads"], right.head_dim)
        derived = config["hidden_size"] // config["num_attention_heads"]
        no_head_dim = KVLayout(right.layers, right.kv_heads, derived)
        sizes = [x.bytes_per_token() / 1024 for x in (no_gqa, no_head_dim, right)]
        print(
            f"{name:<24}{sizes[0]:>7.0f} ({sizes[0] / sizes[2]:.1f}x)"
            f"{sizes[1]:>10.0f} ({sizes[1] / sizes[2]:.1f}x){sizes[2]:>13.0f}"
        )
    print("\nCheck against startup logs that vLLM users posted in public issues:\n")
    return cmd_verify()


def cmd_calc(args) -> int:
    shape = layout(load(args.config), full_attention=args.full_attention)
    per_token = shape.bytes_per_token(args.kv_dtype, args.tp, args.pp)
    print(f"{shape.layers} layers, {shape.kv_heads} KV heads, head_dim {shape.head_dim}")
    print(f"per token, per GPU:  {per_token:,} bytes ({per_token / 1024:g} KiB)")
    print(f"one {args.max_len:,}-token request: {per_token * args.max_len / GIB:.2f} GiB per GPU")
    if args.kv_gib:
        tokens, concurrency = capacity(args.kv_gib * GIB, per_token, args.max_len, args.block_size)
        print(f"{args.kv_gib:g} GiB per GPU holds {tokens:,} tokens")
        print(f"that is {concurrency:.2f} requests of {args.max_len:,} tokens at once")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo")
    commands.add_parser("verify")
    calc = commands.add_parser("calc")
    calc.add_argument("config", type=Path)
    calc.add_argument("--kv-gib", type=float, help="memory for the KV cache on each GPU")
    calc.add_argument("--max-len", type=int, default=8192, help="tokens per request")
    calc.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs")
    calc.add_argument("--pp", type=int, default=1, help="pipeline-parallel stages")
    calc.add_argument("--kv-dtype", choices=DTYPE_BYTES, default="auto")
    calc.add_argument("--block-size", type=int, default=64, help="64 is the vLLM 0.35 default")
    calc.add_argument("--full-attention", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "calc":
        try:
            return cmd_calc(args)
        except Unsupported as error:
            print(f"not supported: {error}", file=sys.stderr)
            return 2
    return cmd_demo() if args.command == "demo" else cmd_verify()


if __name__ == "__main__":
    sys.exit(main())
