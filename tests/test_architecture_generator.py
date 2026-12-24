"""Source/default and export-size regressions; no torch or MLX dependency."""

import base64
import json
import re
import tempfile
import unittest
from pathlib import Path

from tools.generate_train_gpt_mlx_viz import build_architecture, build_explorer, build_explorer_html, build_html


ROOT = Path(__file__).resolve().parents[1]
TORCH_SOURCE = ROOT / "train_gpt.py"
MLX_SOURCE = ROOT / "train_gpt_mlx.py"


class ArchitectureGeneratorTests(unittest.TestCase):
    def modified_source(self, replacements, start=8, trainer=TORCH_SOURCE):
        source = trainer.read_text()
        for before, after in replacements:
            self.assertIn(before, source)
            source = source.replace(before, after, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / trainer.name
            path.write_text(source)
            return build_architecture(path, pkm_start_layer_override=start)

    def test_source_defaults_disable_pkm_without_an_override(self):
        architecture = build_architecture(TORCH_SOURCE)
        self.assertEqual(architecture["derived"]["pkm_source_default_start"], -1)
        self.assertEqual(architecture["derived"]["pkm_effective_start"], -1)
        self.assertEqual(architecture["derived"]["pkm_branch_count"], 0)
        self.assertFalse(any(block["pkm"] for block in architecture["blocks"]))
        self.assertEqual(architecture["derived"]["total_params"], 21_778_504)

    def test_branch_selection_and_parameter_totals(self):
        # Tensor shapes: w_q, k1, k2, values, out, mem_scale, scalar q_gain.
        branch_params = sum((512 * 128, 128 * 64, 128 * 64,
                             16_384 * 128, 128 * 512, 512, 1))
        for start, count in ((-1, 0), (0, 9), (3, 6), (8, 1), (9, 0)):
            with self.subTest(start=start):
                architecture = build_architecture(TORCH_SOURCE, start)
                self.assertEqual(architecture["defaults"]["pkm_start_layer"], -1)
                self.assertEqual(architecture["derived"]["pkm_branch_count"], count)
                self.assertEqual(architecture["derived"]["pkm_params_per_branch"], branch_params)
                self.assertEqual(architecture["derived"]["total_params"], 21_778_504 + count * branch_params)
                self.assertEqual([b["global_index"] for b in architecture["blocks"] if b["pkm"]],
                                 list(range(start, 9)) if count else [])
        architecture = build_architecture(TORCH_SOURCE, 8)
        self.assertEqual(architecture["derived"]["total_params"], 24_023_625)
        self.assertEqual([b["skip_from"]["global_index"] for b in architecture["blocks"] if b["skip_from"]],
                         [3, 2, 1, 0])

    def test_four_bit_levels_still_use_one_byte_per_value(self):
        architecture = build_architecture(TORCH_SOURCE, 8)
        derived = architecture["derived"]
        self.assertEqual(derived["pkm_value_quantization_bits"], 4)
        self.assertEqual(derived["pkm_value_storage_dtype"], "int8")
        self.assertEqual(derived["pkm_value_tensor_bytes_per_branch"], 2_097_152)
        self.assertEqual(derived["pkm_value_scale_bytes_per_branch"], 32_768)
        self.assertEqual(derived["pkm_value_payload_bytes_per_branch"], 2_129_920)
        eight_bit = self.modified_source([
            ('LOWBIT_PKM_BITS = int(os.environ.get("LOWBIT_PKM_BITS", 4))',
             'LOWBIT_PKM_BITS = int(os.environ.get("LOWBIT_PKM_BITS", 8))'),
        ])
        self.assertEqual(eight_bit["derived"]["pkm_value_quantization_bits"], 8)
        self.assertEqual(eight_bit["derived"]["pkm_value_payload_bytes_per_branch"], 2_129_920)

    def test_keep_float_threshold_is_inclusive(self):
        for value_dim, quantized, value_bytes, scale_bytes in ((64, False, 131_072, 0),
                                                              (65, True, 66_560, 2_048)):
            with self.subTest(value_dim=value_dim):
                architecture = self.modified_source([
                    ('pkm_slots_per_side = int(os.environ.get("PKM_SLOTS_PER_SIDE", 128))',
                     'pkm_slots_per_side = int(os.environ.get("PKM_SLOTS_PER_SIDE", 32))'),
                    ('pkm_value_dim = int(os.environ.get("PKM_VALUE_DIM", 128))',
                     f'pkm_value_dim = int(os.environ.get("PKM_VALUE_DIM", {value_dim}))'),
                ])
                derived = architecture["derived"]
                self.assertEqual(derived["pkm_value_export_quantized"], quantized)
                self.assertEqual(derived["pkm_value_tensor_bytes_per_branch"], value_bytes)
                self.assertEqual(derived["pkm_value_scale_bytes_per_branch"], scale_bytes)
                self.assertEqual(derived["pkm_value_payload_bytes_per_branch"], value_bytes + scale_bytes)
                self.assertEqual(derived["pkm_value_storage_dtype"], "int8" if quantized else "float16")
                self.assertEqual(derived["pkm_value_quantization_bits"], 4 if quantized else None)

    def test_source_export_dtypes_determine_storage_bytes(self):
        architecture = self.modified_source([
            ("LOWBIT_PER_ROW_SCALE_DTYPE = torch.float16", "LOWBIT_PER_ROW_SCALE_DTYPE = torch.float32"),
        ])
        self.assertEqual(architecture["derived"]["pkm_value_scale_bytes_per_branch"], 65_536)
        architecture = self.modified_source([
            ('pkm_slots_per_side = int(os.environ.get("PKM_SLOTS_PER_SIDE", 128))',
             'pkm_slots_per_side = int(os.environ.get("PKM_SLOTS_PER_SIDE", 2))'),
            ("LOWBIT_KEEP_FLOAT_STORE_DTYPE = torch.float16", "LOWBIT_KEEP_FLOAT_STORE_DTYPE = torch.float32"),
        ])
        self.assertEqual(architecture["derived"]["pkm_value_payload_bytes_per_branch"], 4 * 128 * 4)
        self.assertEqual(architecture["derived"]["pkm_top_k_effective"], 4)

    def test_untied_pytorch_head_counts_an_additional_matrix(self):
        architecture = self.modified_source([
            ('tie_embeddings = bool(int(os.environ.get("TIE_EMBEDDINGS", "1")))',
             'tie_embeddings = bool(int(os.environ.get("TIE_EMBEDDINGS", "0")))'),
        ])
        self.assertEqual(architecture["components"]["output_head_params"], 524_288)
        self.assertEqual(architecture["derived"]["total_params"], 24_023_625 + 524_288)

    def test_generator_does_not_execute_the_training_script(self):
        architecture = self.modified_source([("class Hyperparameters:", 'raise RuntimeError("must not execute")\n\nclass Hyperparameters:')])
        self.assertEqual(architecture["derived"]["pkm_branch_count"], 1)

    def test_unsupported_model_shapes_and_untied_mlx_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "only supports tied embeddings"):
            self.modified_source([('get("TIE_EMBEDDINGS", "1")', 'get("TIE_EMBEDDINGS", "0")')],
                                 start=None, trainer=MLX_SOURCE)
        for trainer in (MLX_SOURCE, TORCH_SOURCE):
            for setting, old, new in (("MODEL_DIM", 512, 513), ("MODEL_DIM", 512, 520), ("NUM_KV_HEADS", 4, 3)):
                with self.subTest(trainer=trainer.name, setting=setting, value=new), self.assertRaises(ValueError):
                    self.modified_source([(f'get("{setting}", {old})', f'get("{setting}", {new})')],
                                         start=None, trainer=trainer)

    def test_source_references_point_to_the_selected_implementation(self):
        for trainer in (MLX_SOURCE, TORCH_SOURCE):
            architecture = build_architecture(trainer)
            lines = trainer.read_text().splitlines()
            references = architecture["source_lines"]
            self.assertEqual(architecture["source_path"], trainer.name)
            forward = "forward" if trainer == TORCH_SOURCE else "__call__"
            methods = dict.fromkeys(("gpt", "block", "attention", "mlp"), forward)
            methods["loss"] = "forward" if trainer == TORCH_SOURCE else "loss"
            methods["rope"] = "apply_rotary_emb" if trainer == TORCH_SOURCE else "__call__"
            if trainer == TORCH_SOURCE:
                methods["product_key_memory"] = "forward"
            for key, method in methods.items():
                with self.subTest(trainer=trainer.name, operation=key):
                    self.assertTrue(lines[references[key] - 1].strip().startswith(f"def {method}("))

    def test_header_links_are_available_in_both_modes(self):
        for html in (build_explorer_html(build_explorer(ROOT)),
                     build_html(build_architecture(MLX_SOURCE), MLX_SOURCE.name)):
            header = html.split("<header", 1)[1].split("</header>", 1)[0]
            self.assertIn('href="https://rittmuller.com/"', header)
            self.assertIn('href="https://github.com/robertrittmuller/parameter-golf"', header)

    def test_combined_explorer_preserves_both_source_defaults(self):
        explorer = build_explorer(ROOT)
        variants = {variant["id"]: variant for variant in explorer["variants"]}
        self.assertEqual(explorer["initial_variant"], "mlx")
        self.assertEqual(variants["mlx"]["framework"], "MLX")
        self.assertEqual(variants["pytorch"]["framework"], "PyTorch")
        self.assertEqual(variants["mlx"]["architecture"], build_architecture(MLX_SOURCE))
        self.assertEqual(variants["pytorch"]["architecture"], build_architecture(TORCH_SOURCE))
        self.assertEqual(variants["pytorch-pkm"]["architecture"], build_architecture(TORCH_SOURCE, 8))
        self.assertEqual(variants["mlx"]["architecture"]["defaults"]["logit_chunk_tokens"], 0)
        for variant in variants.values():
            architecture = variant["architecture"]
            self.assertEqual(architecture["derived"]["hidden_dim"], 1536)
            self.assertEqual(architecture["derived"]["head_dim"], 64)
            self.assertEqual(architecture["derived"]["kv_dim"], 256)
            self.assertEqual(architecture["defaults"]["qk_gain_init"], 1.5)
            self.assertEqual(architecture["components"]["mlp_params_per_block"], 2 * 512 * 1536)
            self.assertEqual(architecture["components"]["attention_params_per_block"], 2 * 512 * (512 + 256))

    def test_example_override_does_not_change_pytorch_default_configuration(self):
        explorer = build_explorer(ROOT, 7)
        baseline, example = (variant["architecture"] for variant in explorer["variants"][1:])
        self.assertEqual(baseline["derived"]["pkm_effective_start"], -1)
        self.assertEqual(example["derived"]["pkm_effective_start"], 7)
        self.assertEqual(example["derived"]["pkm_branch_count"], 2)

    def test_inactive_override_is_not_labeled_as_an_active_memory_example(self):
        for start in (-1, 9):
            example = build_explorer(ROOT, start)["variants"][-1]
            self.assertEqual(example["architecture"]["derived"]["pkm_branch_count"], 0)
            self.assertIn("PKM inactive", example["label"])

    def test_single_source_mode_uses_the_shared_interface(self):
        architecture = build_architecture(TORCH_SOURCE, 8)
        html = build_html(architecture, TORCH_SOURCE.name)
        embedded = json.loads(re.search(r"const explorer = (\{.*\});", html).group(1))
        self.assertEqual(len(embedded["variants"]), 1)
        self.assertEqual(embedded["variants"][0]["architecture"], architecture)

    def test_checked_in_artifact_matches_sources_and_template(self):
        saved = (ROOT / "artifacts" / "architecture_explorer.html").read_text()
        self.assertEqual(saved, build_explorer_html(build_explorer(ROOT)))

    def test_standalone_explorer_embeds_artwork_and_typeface(self):
        html = build_explorer_html(build_explorer(ROOT))
        assets = ROOT / "tools" / "templates" / "assets"
        for mime, name in (("image/webp", "station.webp"), ("font/woff2", "jost-latin.woff2")):
            with self.subTest(asset=name):
                payload = re.search(rf"data:{mime};base64,([A-Za-z0-9+/=]+)", html)
                self.assertIsNotNone(payload)
                self.assertEqual(base64.b64decode(payload.group(1), validate=True), (assets / name).read_bytes())
        self.assertIn((assets / "jost-LICENSE.txt").read_text(), html)


if __name__ == "__main__":
    unittest.main()
