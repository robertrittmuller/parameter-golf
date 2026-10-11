#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


HTML_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "train_gpt_mlx_architecture.html"
PKM_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "train_gpt_architecture.html"


TARGET_DEFAULTS = {
    "train_seq_len",
    "vocab_size",
    "num_layers",
    "model_dim",
    "num_heads",
    "num_kv_heads",
    "mlp_mult",
    "tie_embeddings",
    "tied_embed_init_std",
    "logit_softcap",
    "rope_base",
    "qk_gain_init",
}

# Present only in scripts that ship the opt-in product-key memory branches.
OPTIONAL_DEFAULTS = {
    "pkm_start_layer",
    "pkm_slots_per_side",
    "pkm_subkey_dim",
    "pkm_value_dim",
    "pkm_top_k",
}


def parse_default_value(node: ast.AST):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -parse_default_value(node.operand)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name == "int":
                return int(parse_default_value(node.args[0]))
            if func_name == "float":
                return float(parse_default_value(node.args[0]))
            if func_name == "bool":
                return bool(parse_default_value(node.args[0]))
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            return parse_default_value(node.args[1])
    raise ValueError(f"Unsupported default expression: {ast.dump(node)}")


def extract_defaults(source_text: str) -> dict[str, int | float | bool]:
    tree = ast.parse(source_text)
    hyperparameters = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Hyperparameters"
    )
    defaults: dict[str, int | float | bool] = {}
    for stmt in hyperparameters.body:
        # Both `name: type = value` (MLX script) and `name = value` (PyTorch script) styles.
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name, value = stmt.target.id, stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name, value = stmt.targets[0].id, stmt.value
        else:
            continue
        if name not in TARGET_DEFAULTS and name not in OPTIONAL_DEFAULTS:
            continue
        defaults[name] = parse_default_value(value)
    missing = TARGET_DEFAULTS - defaults.keys()
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Failed to extract defaults for: {missing_list}")
    return defaults


def line_number(source_lines: list[str], prefix: str) -> int:
    for idx, line in enumerate(source_lines, start=1):
        if line.startswith(prefix):
            return idx
    raise ValueError(f"Could not locate line for prefix {prefix!r}")


def build_architecture(source_path: Path, pkm_start_layer_override: int | None = None) -> dict[str, object]:
    source_text = source_path.read_text()
    source_lines = source_text.splitlines()
    defaults = extract_defaults(source_text)

    dim = int(defaults["model_dim"])
    num_heads = int(defaults["num_heads"])
    num_kv_heads = int(defaults["num_kv_heads"])
    num_layers = int(defaults["num_layers"])
    head_dim = dim // num_heads
    kv_dim = num_kv_heads * head_dim
    hidden_dim = dim * int(defaults["mlp_mult"])
    num_encoder_layers = num_layers // 2
    num_decoder_layers = num_layers - num_encoder_layers
    num_skip_weights = min(num_encoder_layers, num_decoder_layers)

    attention_params = (dim * dim) + (dim * kv_dim) + (dim * kv_dim) + (dim * dim)
    mlp_params = (dim * hidden_dim) + (hidden_dim * dim)
    control_params = (2 * dim) + dim + dim + num_heads
    per_block_params = attention_params + mlp_params + control_params
    embedding_params = int(defaults["vocab_size"]) * dim
    skip_weights_params = num_skip_weights * dim

    # Product-key memory branch sizing (present only when the script defines it).
    has_pkm_defaults = "pkm_start_layer" in defaults
    pkm_source_start = int(defaults.get("pkm_start_layer", -1))
    pkm_effective_start = pkm_source_start if pkm_start_layer_override is None else int(pkm_start_layer_override)
    pkm_params_per_branch = 0
    pkm_slots_total = 0
    pkm_value_bytes_int4 = 0
    if has_pkm_defaults:
        slots_per_side = int(defaults.get("pkm_slots_per_side", 128))
        subkey_dim = int(defaults.get("pkm_subkey_dim", 64))
        value_dim = int(defaults.get("pkm_value_dim", 128))
        pkm_slots_total = slots_per_side * slots_per_side
        pkm_params_per_branch = (
            (dim * 2 * subkey_dim)               # w_q query projection
            + (2 * slots_per_side * subkey_dim)  # k1/k2 subkey tables
            + (pkm_slots_total * value_dim)      # values table (the byte sink)
            + (value_dim * dim)                  # out projection
            + dim                                # mem_scale per-channel gate
            + 1                                  # q_gain temperature
        )
        pkm_value_bytes_int4 = (pkm_slots_total * value_dim) // 2  # int4 packing

    blocks: list[dict[str, object]] = []
    pkm_branch_count = 0
    for block_index in range(num_layers):
        stage = "encoder" if block_index < num_encoder_layers else "decoder"
        stage_index = block_index if stage == "encoder" else block_index - num_encoder_layers
        skip_from = None
        if stage == "decoder" and stage_index < num_skip_weights:
            paired_encoder_idx = num_encoder_layers - 1 - stage_index
            skip_from = {
                "label": f"Block {paired_encoder_idx + 1}",
                "global_index": paired_encoder_idx,
            }
        has_pkm = has_pkm_defaults and 0 <= pkm_effective_start <= block_index
        if has_pkm:
            pkm_branch_count += 1
        blocks.append(
            {
                "id": f"block_{block_index}",
                "label": f"Block {block_index + 1}",
                "global_index": block_index,
                "stage": stage,
                "stage_index": stage_index,
                "params": per_block_params + (pkm_params_per_branch if has_pkm else 0),
                "skip_from": skip_from,
                "pkm": has_pkm,
            }
        )

    blocks_total_params = (per_block_params * num_layers) + (pkm_params_per_branch * pkm_branch_count)
    total_params = embedding_params + skip_weights_params + blocks_total_params

    features = [
        {
            "title": "U-Net-like depth split",
            "body": (
                f"Depth {num_layers} is split into {num_encoder_layers} encoder blocks and "
                f"{num_decoder_layers} decoder blocks. Decoder blocks consume skips in reverse order."
            ),
        },
        {
            "title": "Grouped-query attention",
            "body": (
                f"Queries use {num_heads} heads while keys and values use only {num_kv_heads} heads, "
                f"shrinking KV projection width to {kv_dim} without changing query width."
            ),
        },
        {
            "title": "Per-block parameter hotspot",
            "body": (
                f"The MLP contributes {mlp_params:,} parameters per block, or "
                f"{(mlp_params / per_block_params) * 100:.1f}% of block parameters."
            ),
        },
        {
            "title": "Residual control surfaces",
            "body": (
                f"`resid_mix`, `attn_scale`, `mlp_scale`, and `q_gain` add only {control_params:,} parameters "
                f"per block, making them cheap levers for architectural experiments."
            ),
        },
        {
            "title": "Shared embedding/output matrix",
            "body": (
                f"The embedding table holds {embedding_params:,} parameters and is reused as the output head, "
                "so vocabulary or width changes affect both ends of the model."
            ),
        },
        {
            "title": "Stability-biased initialization",
            "body": "Attention and MLP output projections are zero-initialized, keeping the early network close to identity.",
        },
        {
            "title": "Normalized rotary attention",
            "body": (
                f"Queries and keys are RMS-normalized before RoPE, then scaled by per-head `q_gain` "
                f"initialized to {defaults['qk_gain_init']}."
            ),
        },
    ]

    if has_pkm_defaults:
        features.extend(
            [
                {
                    "title": "Product-key memory branches (opt-in)",
                    "body": (
                        f"Blocks from index {pkm_effective_start} carry a sparse lookup after their MLP: "
                        f"{pkm_slots_total:,} slots scored as an outer sum of two subkey matmuls, so addressing costs "
                        "O(C1+C2) instead of one giant key matrix. Rationale: bits-per-byte is memorization-heavy, "
                        "and a retrieved table buys recall capacity per byte that dense width cannot match."
                    ),
                },
                {
                    "title": "Why PKM trains on AdamW, not Muon",
                    "body": (
                        "Top-k retrieval produces row-sparse gradients: each step touches only k of N value rows. "
                        "Muon orthogonalizes dense update matrices and assumes gradient density, so PKM tensors route "
                        "to AdamW instead, with the value table on an embedding-style learning rate."
                    ),
                },
                {
                    "title": "int4 value-table export",
                    "body": (
                        "Retrieved rows pass through softmax weights rather than dot products, so per-row quantization "
                        "noise does not compound; the table tolerates fewer bits than the MLP floor. The lowbit exporter "
                        f"gains a dedicated 'pkm' category ({pkm_value_bytes_int4:,} bytes for this table at int4), and the "
                        "quantize/dequantize roundtrip measured under 0.002 bpb of drift."
                    ),
                },
                {
                    "title": "fp32 retrieval under autocast",
                    "body": (
                        "The normalize/score/softmax path runs in fp32 even when the body computes in bf16: A/B runs showed "
                        "fused low-precision retrieval measurably degraded training, so the precision here buys more than it costs."
                    ),
                },
                {
                    "title": "Silent-at-init gating",
                    "body": (
                        "`mem_scale` is ones-initialized while the PKM `out` projection starts at zero (matching the house "
                        "_zero_init convention), so the residual stream is unperturbed until gradients move `out` first."
                    ),
                },
            ]
        )

    source_lines_map = {
        "attention": line_number(source_lines, "class CausalSelfAttention"),
        "mlp": line_number(source_lines, "class MLP"),
        "block": line_number(source_lines, "class Block"),
        "gpt": line_number(source_lines, "class GPT"),
    }
    if any(line.startswith("class ProductKeyMemory") for line in source_lines):
        source_lines_map["product_key_memory"] = line_number(source_lines, "class ProductKeyMemory")

    derived = {
        "head_dim": head_dim,
        "kv_dim": kv_dim,
        "hidden_dim": hidden_dim,
        "num_encoder_layers": num_encoder_layers,
        "num_decoder_layers": num_decoder_layers,
        "num_skip_weights": num_skip_weights,
        "total_params": total_params,
    }
    components = {
        "embedding_params": embedding_params,
        "attention_params_per_block": attention_params,
        "mlp_params_per_block": mlp_params,
        "control_params_per_block": control_params,
        "per_block_params": per_block_params,
        "blocks_total_params": blocks_total_params,
        "skip_weights_params": skip_weights_params,
    }
    if has_pkm_defaults:
        derived.update(
            {
                "pkm_effective_start": pkm_effective_start,
                "pkm_source_default_start": pkm_source_start,
                "pkm_params_per_branch": pkm_params_per_branch,
                "pkm_slots_total": pkm_slots_total,
                "pkm_value_bytes_int4": pkm_value_bytes_int4,
                "pkm_branch_count": pkm_branch_count,
            }
        )
        components["pkm_params_per_branch"] = pkm_params_per_branch

    return {
        "source_path": str(source_path),
        "source_lines": source_lines_map,
        "defaults": defaults,
        "derived": derived,
        "components": components,
        "blocks": blocks,
        "features": features,
    }


def build_html(architecture: dict[str, object], source_name: str) -> str:
    template_path = PKM_TEMPLATE_PATH if "pkm_start_layer" in architecture["defaults"] else HTML_TEMPLATE_PATH
    architecture_json = json.dumps(architecture, separators=(",", ":")).replace("</", "<\\/")
    pkm_sentence = ""
    if "pkm_start_layer" in architecture["defaults"]:
        pkm_sentence = (
            " Where enabled via PKM_START_LAYER, product-key memory branches add a sparse top-k lookup "
            "after the MLP of selected blocks."
        )
    return (
        template_path.read_text().replace("__ARCHITECTURE_JSON__", architecture_json)
        .replace("__SOURCE_NAME__", source_name)
        .replace("__PKM_SENTENCE__", pkm_sentence)
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate an interactive HTML5 architecture map for a training script.")
    parser.add_argument(
        "--source",
        type=Path,
        default=root / "train_gpt_mlx.py",
        help="Path to the source training script.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "artifacts" / "train_gpt_mlx_architecture.html",
        help="Output HTML path.",
    )
    parser.add_argument(
        "--pkm-start-layer",
        type=int,
        default=None,
        help="Visualize product-key memory branches as if PKM_START_LAYER were this value "
        "(only meaningful for sources that define the PKM hyperparameters).",
    )
    args = parser.parse_args()

    architecture = build_architecture(args.source.resolve(), pkm_start_layer_override=args.pkm_start_layer)
    html = build_html(architecture, args.source.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
