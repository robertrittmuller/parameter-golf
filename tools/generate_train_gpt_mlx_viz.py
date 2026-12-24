#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import base64
import json
from pathlib import Path


HTML_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "architecture_explorer.html"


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

# Implementation-specific settings: MLX loss chunking and PyTorch memory.
OPTIONAL_DEFAULTS = {
    "logit_chunk_tokens",
    "pkm_start_layer",
    "pkm_slots_per_side",
    "pkm_subkey_dim",
    "pkm_value_dim",
    "pkm_top_k",
}

EXPORT_DEFAULTS = {
    "LOWBIT_KEEP_FLOAT_MAX_NUMEL",
    "LOWBIT_KEEP_FLOAT_STORE_DTYPE",
    "LOWBIT_PER_ROW_SCALE_DTYPE",
    "LOWBIT_PKM_BITS",
}
FLOAT_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}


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


def extract_export_defaults(source_text: str) -> dict[str, int | str]:
    """Read the PyTorch export policy without importing or executing the trainer."""
    defaults: dict[str, int | str] = {}
    for stmt in ast.parse(source_text).body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if not isinstance(target, ast.Name) or target.id not in EXPORT_DEFAULTS:
            continue
        value = stmt.value
        if target.id.endswith("DTYPE"):
            if not (
                isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                and value.value.id == "torch" and value.attr in FLOAT_DTYPE_BYTES
            ):
                raise ValueError(f"Unsupported export dtype: {ast.dump(value)}")
            defaults[target.id] = value.attr
        else:
            defaults[target.id] = int(parse_default_value(value))
    missing = EXPORT_DEFAULTS - defaults.keys()
    if missing:
        raise ValueError(f"Failed to extract export defaults for: {', '.join(sorted(missing))}")
    return defaults


def pkm_value_payload(slots: int, value_dim: int, export_defaults: dict[str, int | str]) -> dict[str, object]:
    """Value-table tensor bytes before torch.save metadata and compression.

    The default keep-name patterns do not match PKM values. Small tables pass
    through in the float storage dtype; large tables use int8 containers even
    when their quantization levels use fewer than eight bits.
    """
    numel = slots * value_dim
    quantized = numel > int(export_defaults["LOWBIT_KEEP_FLOAT_MAX_NUMEL"])
    storage_dtype = "int8" if quantized else str(export_defaults["LOWBIT_KEEP_FLOAT_STORE_DTYPE"])
    value_bytes = numel * (1 if quantized else FLOAT_DTYPE_BYTES[storage_dtype])
    scale_bytes = slots * FLOAT_DTYPE_BYTES[str(export_defaults["LOWBIT_PER_ROW_SCALE_DTYPE"])] if quantized else 0
    return {
        "pkm_value_export_quantized": quantized,
        "pkm_value_storage_dtype": storage_dtype,
        "pkm_value_quantization_bits": int(export_defaults["LOWBIT_PKM_BITS"]) if quantized else None,
        "pkm_value_tensor_bytes_per_branch": value_bytes,
        "pkm_value_scale_bytes_per_branch": scale_bytes,
        "pkm_value_payload_bytes_per_branch": value_bytes + scale_bytes,
    }


def implementation_lines(source_text: str, pytorch: bool) -> dict[str, int]:
    """Link each operation to its implementation in the selected trainer."""
    definitions = {
        node.name: node for node in ast.parse(source_text).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    forward = "forward" if pytorch else "__call__"

    def method(cls: str, name: str = forward) -> int:
        return next(
            node.lineno for node in definitions[cls].body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )

    lines = {
        "attention": method("CausalSelfAttention"),
        "mlp": method("MLP"),
        "block": method("Block"),
        "gpt": method("GPT"),
        "loss": method("GPT", "forward" if pytorch else "loss"),
        "rope": definitions["apply_rotary_emb"].lineno if pytorch else method("CausalSelfAttention"),
    }
    if pytorch:
        lines["product_key_memory"] = method("ProductKeyMemory")
    return lines


def build_architecture(source_path: Path, pkm_start_layer_override: int | None = None) -> dict[str, object]:
    source_text = source_path.read_text()
    defaults = extract_defaults(source_text)
    has_pkm_defaults = "pkm_start_layer" in defaults
    if not has_pkm_defaults and not defaults["tie_embeddings"]:
        raise ValueError("train_gpt_mlx.py only supports tied embeddings")

    dim = int(defaults["model_dim"])
    num_heads = int(defaults["num_heads"])
    num_kv_heads = int(defaults["num_kv_heads"])
    num_layers = int(defaults["num_layers"])
    if min(dim, num_heads, num_kv_heads, num_layers) <= 0:
        raise ValueError("Model width, head counts and layer count must be positive")
    if dim % num_heads or num_heads % num_kv_heads:
        raise ValueError("Model width must divide evenly into query heads, and query heads into KV groups")
    head_dim = dim // num_heads
    if head_dim % 2:
        raise ValueError("head_dim must be even for RoPE")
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
    pkm_source_start = int(defaults.get("pkm_start_layer", -1))
    pkm_effective_start = pkm_source_start if pkm_start_layer_override is None else int(pkm_start_layer_override)
    pkm_params_per_branch = 0
    pkm_slots_total = 0
    export_defaults = {}
    pkm_payload = {}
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
        export_defaults = extract_export_defaults(source_text)
        pkm_payload = pkm_value_payload(pkm_slots_total, value_dim, export_defaults)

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
    output_head_params = 0 if defaults["tie_embeddings"] else embedding_params
    total_params = embedding_params + output_head_params + skip_weights_params + blocks_total_params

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
                f"{(mlp_params / per_block_params) * 100:.1f}% of block parameters"
                + (" before adding any optional PKM branch." if has_pkm_defaults else ".")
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
            "title": "Shared embedding/output matrix" if defaults["tie_embeddings"] else "Separate embedding and output matrices",
            "body": (
                f"The embedding table holds {embedding_params:,} parameters and is reused as the output head, "
                "so vocabulary or width changes affect both ends of the model."
            ) if defaults["tie_embeddings"] else (
                f"The embedding table and the separate output head each hold {embedding_params:,} parameters. "
                "Both matrices count toward the model total."
            ),
        },
        {
            "title": "Stability-biased initialization",
            "body": "Attention and MLP output projections start at zero. Each block initially passes its input through, including any skip added before the block.",
        },
        {
            "title": "Normalized rotary attention",
            "body": (
                f"Queries and keys are RMS-normalized before RoPE. Only queries are then scaled by per-head `q_gain` "
                f"initialized to {defaults['qk_gain_init']}."
            ),
        },
    ]

    if has_pkm_defaults:
        pkm_status = (
            f"Active PKM branches: {pkm_branch_count}, starting at zero-based block index {pkm_effective_start}. "
            "Each runs after its block's MLP residual. "
            if pkm_branch_count else
            f"No memory branches are active with PKM_START_LAYER={pkm_effective_start}. "
        )
        if pkm_payload["pkm_value_export_quantized"]:
            export_description = (
                f"The source default LOWBIT_PKM_BITS={export_defaults['LOWBIT_PKM_BITS']} sets the quantization levels, "
                "but quantized values are stored in torch.int8 containers, one byte per value; there is no bit packing. "
                f"Each branch's value table uses {pkm_payload['pkm_value_tensor_bytes_per_branch']:,} value bytes plus "
                f"{pkm_payload['pkm_value_scale_bytes_per_branch']:,} bytes of {export_defaults['LOWBIT_PER_ROW_SCALE_DTYPE']} "
                f"row scales, or {pkm_payload['pkm_value_payload_bytes_per_branch']:,} raw tensor bytes. "
            )
        else:
            export_description = (
                f"This table has {pkm_slots_total * value_dim:,} values, at or below the source's "
                f"{export_defaults['LOWBIT_KEEP_FLOAT_MAX_NUMEL']:,}-element keep-float threshold. "
                f"It passes through as {pkm_payload['pkm_value_storage_dtype']}, using "
                f"{pkm_payload['pkm_value_payload_bytes_per_branch']:,} bytes per branch with no quantization scales. "
            )
        export_description += (
            "These are estimates under the source export defaults. torch.save adds serialization metadata, "
            "then zstd (or zlib when zstd is unavailable) compresses the payload; final file size depends on the weights."
        )
        features.extend(
            [
                {
                    "title": "Product-key memory branches (opt-in)",
                    "body": (
                        pkm_status
                        + "Factorized keys use two small subkey matmuls, but the implementation materializes the full "
                        f"C1 x C2 grid of {pkm_slots_total:,} scores per token and searches it with top-k. "
                        "Score-grid construction and storage scale with C1*C2; only the subsequent value gather is sparse."
                    ),
                },
                {
                    "title": "PKM optimizer routing",
                    "body": (
                        f"Each token gathers up to {min(int(defaults['pkm_top_k']), pkm_slots_total)} value rows; "
                        "a batch can select many more rows. The value table and PKM query/output projections and subkeys "
                        "use AdamW, with separate learning rates for the values and other PKM matrices. "
                        "The scalar q_gain and per-channel mem_scale join the scalar AdamW group."
                    ),
                },
                {
                    "title": "Value-table export: tensor bytes before compression",
                    "body": export_description,
                },
                {
                    "title": "fp32 retrieval under autocast",
                    "body": (
                        "PKM disables CUDA autocast and computes the query projection, normalized subkey scores, "
                        "full score grid, top-k softmax and weighted value sum in fp32. The mixed values are then cast "
                        "to the residual stream dtype before the output projection."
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
                "pkm_top_k_effective": min(int(defaults["pkm_top_k"]), pkm_slots_total),
                "pkm_branch_count": pkm_branch_count,
                **pkm_payload,
            }
        )
        components["pkm_params_per_branch"] = pkm_params_per_branch
        components["output_head_params"] = output_head_params

    architecture = {
        "source_path": source_path.name,
        "source_lines": implementation_lines(source_text, has_pkm_defaults),
        "defaults": defaults,
        "derived": derived,
        "components": components,
        "blocks": blocks,
        "features": features,
    }
    if has_pkm_defaults:
        architecture["export_defaults"] = export_defaults
    return architecture


def model_variant(architecture: dict[str, object], source_name: str, variant_id: str, label: str) -> dict[str, object]:
    return {
        "id": variant_id,
        "label": label,
        "framework": "PyTorch" if "pkm_start_layer" in architecture["defaults"] else "MLX",
        "source_name": source_name,
        "architecture": architecture,
    }


def build_explorer(root: Path, pkm_start_layer_override: int | None = None) -> dict[str, object]:
    mlx = build_architecture(root / "train_gpt_mlx.py")
    pytorch = build_architecture(root / "train_gpt.py")
    start = int(pytorch["defaults"]["num_layers"]) - 1 if pkm_start_layer_override is None else pkm_start_layer_override
    pkm = build_architecture(root / "train_gpt.py", start)
    return {
        "initial_variant": "mlx",
        "variants": [
            model_variant(mlx, "train_gpt_mlx.py", "mlx", "MLX · source defaults"),
            model_variant(pytorch, "train_gpt.py", "pytorch", "PyTorch · source defaults"),
            model_variant(pkm, "train_gpt.py", "pytorch-pkm",
                          f"PyTorch + PKM · start index {start}" if pkm["derived"]["pkm_branch_count"]
                          else f"PyTorch · PKM inactive (index {start})"),
        ],
    }


def build_explorer_html(explorer: dict[str, object]) -> str:
    # Inline the artwork and type so a copied HTML file works offline.
    assets = HTML_TEMPLATE_PATH.parent / "assets"
    template = HTML_TEMPLATE_PATH.read_text()
    for placeholder, filename in (
        ("__STATION_WEBP__", "station.webp"),
        ("__JOST_WOFF2__", "jost-latin.woff2"),
    ):
        encoded = base64.b64encode((assets / filename).read_bytes()).decode("ascii")
        template = template.replace(placeholder, encoded)
    template = template.replace("__JOST_LICENSE__", (assets / "jost-LICENSE.txt").read_text())
    explorer_json = json.dumps(explorer, separators=(",", ":")).replace("</", "<\\/")
    return template.replace("__EXPLORER_JSON__", explorer_json)


def build_html(architecture: dict[str, object], source_name: str) -> str:
    """Single-source mode uses the same interface as the combined explorer."""
    variant = model_variant(architecture, source_name, "source", source_name)
    return build_explorer_html({"initial_variant": "source", "variants": [variant]})


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate the combined MLX and PyTorch/PKM architecture explorer.")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional training script for a single-source explorer; by default include both implementations.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "artifacts" / "architecture_explorer.html",
        help="Output HTML path.",
    )
    parser.add_argument(
        "--pkm-start-layer",
        type=int,
        default=None,
        help="PKM example start index (default: last PyTorch block). In single-source mode, override that source's PKM start.",
    )
    args = parser.parse_args()

    if args.source is None:
        html = build_explorer_html(build_explorer(root, args.pkm_start_layer))
    else:
        architecture = build_architecture(args.source.resolve(), pkm_start_layer_override=args.pkm_start_layer)
        html = build_html(architecture, args.source.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
