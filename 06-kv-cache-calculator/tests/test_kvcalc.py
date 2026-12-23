import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("kvcalc", ROOT / "kvcalc.py")
kvcalc = importlib.util.module_from_spec(spec)
sys.modules["kvcalc"] = kvcalc
spec.loader.exec_module(kvcalc)


def config(name):
    return kvcalc.load(ROOT / "configs" / f"{name}.json")


def per_token(name, *args):
    return kvcalc.layout(config(name)).bytes_per_token(*args)


def test_opt_13b_matches_the_pagedattention_paper():
    # Section 3: "2 x 5120 x 40 x 2", which the paper rounds to 800 KB
    assert per_token("opt-13b") == 2 * 5120 * 40 * 2 == 800 * 1024


@pytest.mark.parametrize(
    ("name", "tokens", "published_gb"),
    [
        ("llama-3.1-8b", 16_000, 1.95),
        ("llama-3.1-8b", 128_000, 15.62),
        ("llama-3.3-70b", 16_000, 4.88),
        ("llama-3.3-70b", 128_000, 39.06),
    ],
)
def test_hugging_face_llama_31_table(name, tokens, published_gb):
    assert per_token(name) * tokens / kvcalc.GIB == pytest.approx(published_gb, abs=0.006)


def test_published_405b_figure_is_twice_what_the_current_config_gives():
    ours = per_token("llama-3.1-405b") * 128_000 / kvcalc.GIB
    assert 2 * ours == pytest.approx(123.05, abs=0.006)


@pytest.mark.parametrize("row", kvcalc.verify_rows(), ids=lambda r: str(r["issue"]))
def test_vllm_startup_logs(row):
    assert row["ok"], f"predicted {row['predicted']:,}, vLLM logged {row['tokens']:,}"


def test_explicit_head_dim_wins_over_hidden_size():
    qwen = config("qwen3-0.6b")
    assert qwen["hidden_size"] // qwen["num_attention_heads"] == 64
    assert kvcalc.layout(qwen).head_dim == 128


def test_more_gpus_than_kv_heads_stops_helping():
    assert per_token("llama-3.1-8b", "auto", 8) == per_token("llama-3.1-8b", "auto", 16)
    assert per_token("llama-3.1-8b", "auto", 4) == 2 * per_token("llama-3.1-8b", "auto", 8)


def test_mla_stores_one_latent_vector_and_is_not_split_by_tensor_parallelism():
    assert per_token("deepseek-v3") == 61 * (512 + 64) * 2
    assert per_token("deepseek-v3", "auto", 8) == per_token("deepseek-v3")


@pytest.mark.parametrize("name", ["gpt-oss-20b", "gemma-3-12b"])
def test_sliding_window_models_are_refused_unless_an_upper_bound_is_asked_for(name):
    with pytest.raises(kvcalc.Unsupported):
        kvcalc.layout(config(name))
    assert (
        kvcalc.layout(config(name), full_attention=True).layers
        == (config(name)["num_hidden_layers"])
    )


def test_other_hybrid_layers_are_always_refused():
    hybrid = config("qwen3-8b") | {"layer_types": ["full_attention", "linear_attention"]}
    with pytest.raises(kvcalc.Unsupported):
        kvcalc.layout(hybrid, full_attention=True)


def test_mamba_configs_are_refused():
    # Jamba marks its Mamba layers with mamba_ fields and has no layer_types.
    jamba = config("qwen3-8b") | {"mamba_d_state": 16, "attn_layer_period": 8}
    with pytest.raises(kvcalc.Unsupported, match="Mamba layers"):
        kvcalc.layout(jamba, full_attention=True)
    # Pure Mamba models have no attention heads at all.
    with pytest.raises(kvcalc.Unsupported, match="no num_attention_heads"):
        kvcalc.layout({"num_hidden_layers": 24, "hidden_size": 768, "state_size": 16})


def test_a_request_takes_whole_blocks():
    # 10 blocks of 64 tokens; a 65-token request needs two of them
    assert kvcalc.capacity(640, per_token=1, max_len=65, block=64) == (640, 5.0)
    assert kvcalc.capacity(639, per_token=1, max_len=64, block=64) == (576, 9.0)
