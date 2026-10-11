"""Source/default and export-size regressions; no torch or MLX dependency."""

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
    def modified_source(self, replacements, start=8):
        source = TORCH_SOURCE.read_text()
        for before, after in replacements:
            self.assertIn(before, source)
            source = source.replace(before, after, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_gpt.py"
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

    def test_example_override_does_not_change_pytorch_default_configuration(self):
        explorer = build_explorer(ROOT, 7)
        baseline, example = (variant["architecture"] for variant in explorer["variants"][1:])
        self.assertEqual(baseline["derived"]["pkm_effective_start"], -1)
        self.assertEqual(example["derived"]["pkm_effective_start"], 7)
        self.assertEqual(example["derived"]["pkm_branch_count"], 2)

    def test_single_source_mode_uses_the_shared_interface(self):
        architecture = build_architecture(TORCH_SOURCE, 8)
        html = build_html(architecture, TORCH_SOURCE.name)
        embedded = json.loads(re.search(r"const explorer = (\{.*\});", html).group(1))
        self.assertEqual(len(embedded["variants"]), 1)
        self.assertEqual(embedded["variants"][0]["architecture"], architecture)

    def test_checked_in_artifact_matches_sources_and_template(self):
        saved = (ROOT / "artifacts" / "architecture_explorer.html").read_text()
        embedded = json.loads(re.search(r"const explorer = (\{.*\});", saved).group(1))
        explorer = build_explorer(ROOT)
        for actual, expected in zip(embedded["variants"], explorer["variants"]):
            # The generator records an absolute path, which varies by checkout.
            expected["architecture"]["source_path"] = actual["architecture"]["source_path"]
        self.assertEqual(saved, build_explorer_html(explorer))


if __name__ == "__main__":
    unittest.main()
