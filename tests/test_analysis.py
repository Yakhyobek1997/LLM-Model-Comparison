"""Unit tests for configuration, metrics, matrices, and report metadata."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from model_analysis.comparison import between_model_matrices
from model_analysis.config import AnalysisConfig
from model_analysis.metrics import calculate_pair
from model_analysis.reporting import save_between_model_result


class FakeParameterStore:
    def __init__(self) -> None:
        self.values = {
            "solar": torch.tensor([1.0, 2.0, 3.0]),
            "glm": torch.tensor([1.0, 2.0, 4.0]),
            "phi": torch.tensor([2.0, 3.0, 4.0]),
        }

    def parameters_for(
        self,
        model_name: str,
        layer_index: int,
    ) -> dict[str, torch.Tensor]:
        del layer_index
        return {"input_layernorm": self.values[model_name]}


class AnalysisTests(unittest.TestCase):
    def test_normalized_l2_is_symmetric(self) -> None:
        first = torch.tensor([1.0, 2.0, 3.0])
        second = torch.tensor([2.0, 4.0, 6.0])
        forward = calculate_pair(first, second, "normalized_l2")
        backward = calculate_pair(second, first, "normalized_l2")
        self.assertAlmostEqual(forward, backward, places=7)
        self.assertGreater(forward, 0.0)

    def test_between_model_matrix_is_symmetric(self) -> None:
        matrices = between_model_matrices(
            models=FakeParameterStore(),
            layer_indices=(0, 0, 0),
            parameters=("input_layernorm",),
            device=torch.device("cpu"),
            dtype=torch.float32,
            metric="normalized_l2",
        )
        matrix = matrices["input_layernorm"]
        self.assertTrue(torch.allclose(matrix, matrix.T))
        self.assertTrue(torch.allclose(torch.diag(matrix), torch.zeros(3)))

    def test_configuration_returns_minimal_required_layers(self) -> None:
        config = AnalysisConfig(
            layers=(10, 20, 30),
            mixed_layers=(10, 25, 35),
            metrics=("cosine",),
            parameters=("input_layernorm",),
            output_dir=Path("outputs"),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        config.validate()
        self.assertEqual(config.required_layers_by_model()["solar"], (10, 20, 30))
        self.assertEqual(config.required_layers_by_model()["glm"], (10, 20, 25, 30))
        self.assertEqual(config.required_layers_by_model()["phi"], (10, 20, 30, 35))

    def test_report_uses_schema_version_three(self) -> None:
        matrix = torch.tensor(
            [
                [1.0, 0.9, 0.8],
                [0.9, 1.0, 0.7],
                [0.8, 0.7, 1.0],
            ]
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, json_path = save_between_model_result(
                matrices={"input_layernorm": matrix},
                output_dir=Path(temporary_directory),
                layer_indices=(10, 10, 10),
                parameters=("input_layernorm",),
                metric="cosine",
                dpi=40,
            )
            payload = json.loads(json_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["schema_version"], 3)
        self.assertEqual(payload["comparison_type"], "between_models")
        self.assertTrue(payload["metric_info"]["symmetric"])
        self.assertIn("definition", payload["metric_info"])
        self.assertIn("closest_pair", payload["summary"]["input_layernorm"])


if __name__ == "__main__":
    unittest.main()
