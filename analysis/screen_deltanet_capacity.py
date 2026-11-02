"""Reproduce the metadata-only Kimi Linear capacity screen; no weights or CUDA."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/deltanet-model-screen-20261019"
GIB = 2**30


def main():
    config = json.loads((DATA / "kimi-config.json").read_text())
    index = json.loads((DATA / "kimi-model.safetensors.index.json").read_text())
    api = json.loads((DATA / "kimi-hf-api.json").read_text())
    glm = json.loads((DATA / "glm53-flash-config.json").read_text())["text_config"]
    linear = config["linear_attn_config"]
    layers = len(linear["full_attn_layers"])
    # Absorbed MLA stores one latent plus the shared key component, not per-head K/V.
    kv_bytes_per_token = layers * (config["kv_lora_rank"] + config["qk_rope_head_dim"]) * 2
    recurrent = len(linear["kda_layers"]) * linear["num_heads"] * linear["head_dim"]**2 * 4
    conv = len(linear["kda_layers"]) * 3 * linear["num_heads"] * linear["head_dim"] * linear["short_conv_kernel_size"] * 2
    weights = index["metadata"]["total_size"]
    fixed = recurrent + conv
    rows = []
    for tokens in (262144, 524288, 786432, config["model_max_length"]):
        kv = tokens * kv_bytes_per_token
        rows.append({"total_tokens": tokens, "compressed_bf16_kv_GiB": kv / GIB,
                     "weights_plus_states_plus_kv_GiB": (weights + fixed + kv) / GIB,
                     "within_official_context": tokens <= config["model_max_length"]})
    report = {
        "date": "2026-10-19",
        "scope": "Single GPU, batch one, all weights and recurrent states on GPU; no native sparse attention; official context only.",
        "decision": {
            "exact_gated_deltanet": "No verified robust candidate found in this screen.",
            "deltanet_family_including_kda": "Kimi Linear 48B A3B BF16 is a conditional capacity-pilot candidate, not a validated primary experiment.",
            "glm_5_3_flash": "Excluded: native DeepSeek Sparse Attention; 320B total weights also exceed 96 GiB at ordinary 4-bit precision.",
        },
        "kimi": {
            "repo": "moonshotai/Kimi-Linear-48B-A3B-Instruct",
            "observed_revision": api["sha"],
            "total_parameters": index["metadata"]["total_parameters"],
            "checkpoint_tensor_bytes": weights,
            "checkpoint_tensor_GiB": weights / GIB,
            "kda_layers": len(linear["kda_layers"]),
            "global_non_sparse_mla_layers": layers,
            "official_context_tokens": config["model_max_length"],
            "compressed_bf16_kv_bytes_per_token_all_layers": kv_bytes_per_token,
            "estimated_fixed_state_GiB": fixed / GIB,
            "capacity_rows": rows,
            "zero_workspace_96GiB_crossover_tokens": int((96 * GIB - weights - fixed) / kv_bytes_per_token),
            "bf16_weights_fp8_latent_kv_1M_GiB_before_scales_workspace": (weights + fixed + config["model_max_length"] * kv_bytes_per_token / 2) / GIB,
            "ideal_fp8_weights_bf16_latent_kv_1M_GiB_before_scales_workspace": (weights / 2 + fixed + config["model_max_length"] * kv_bytes_per_token) / GIB,
            "limits": [
                "KDA refines Gated DeltaNet; it is not the unchanged Qwen GDN layer.",
                "Checkpoint tensor payload approximates resident weights; not measured CUDA allocation.",
                "Fixed-state estimate assumes FP32 recurrent state and BF16 convolution state.",
                "Calculations exclude CUDA context, workspace, temporary copies, allocation fragmentation, logits and graph capture.",
                "An actual 96 GB GPU's usable memory has not been probed; 96 GiB is a comparison ceiling here.",
                "KV offload leaves only about 4.46 GiB before runtime overhead; successful single-card deployment is unproven.",
                "FP8 weights likely remove capacity pressure and must be a practical alternative baseline if supported and accurate.",
                "HF reference code caches expanded per-head K/V; that inflated cache is not used for the capacity claim.",
                "Existing Qwen layer discovery, cache class and hooks require an MLA/KDA adapter; latent-space retrieval and centroid compensation need validation.",
                "Long-context prefill must avoid materializing the entire KV on GPU; existing retrieval path currently performs dense prefill first.",
                "No model weights downloaded, remote model code executed, or CUDA experiment run.",
            ],
            "sources": [
                "https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct",
                "https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/raw/main/config.json",
                "https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/raw/main/model.safetensors.index.json",
                "https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/raw/main/modeling_kimi.py",
                "https://raw.githubusercontent.com/vllm-project/vllm/v0.20.0/vllm/model_executor/models/kimi_linear.py",
            ],
        },
        "glm_5_3_flash": {
            "kda_layers": len(glm["linear_attn_config"]["kda_layers"]),
            "native_sparse_layers": glm["layer_types"].count("deepseek_sparse_attention"),
            "index_topk": glm["index_topk"],
            "max_position_embeddings": glm["max_position_embeddings"],
            "ideal_4bit_320B_weights_GiB": 320e9 * .5 / GIB,
            "source": "https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json",
        },
        "snapshot_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in DATA.iterdir() if p.is_file() and p.name != "screen.json"},
    }
    (DATA / "screen.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"kimi_capacity": rows, "decision": report["decision"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
