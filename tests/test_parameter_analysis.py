"""Unit tests for configuration, metrics, matrices, and report metadata."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from parameter_analysis.comparison_matrices import between_model_matrices
from parameter_analysis.analysis_settings import AnalysisConfig
from parameter_analysis.metric_definitions import calculate_pair
from parameter_analysis.parameter_extraction import prepare_parameter
from parameter_analysis.report_generation import (
    save_between_model_result,
    similarity_score_matrices,
)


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


class ParameterAnalysisTests(unittest.TestCase):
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

    def test_sorted_quantile_alignment_is_permutation_invariant(self) -> None:
        first = torch.tensor([3.0, 1.0, 2.0])
        second = torch.tensor([2.0, 3.0, 1.0])
        aligned_first = prepare_parameter(first, "sorted_quantile")
        aligned_second = prepare_parameter(second, "sorted_quantile")
        self.assertTrue(torch.equal(aligned_first, aligned_second))
        self.assertAlmostEqual(
            calculate_pair(aligned_first, aligned_second, "cosine"),
            1.0,
            places=6,
        )

    def test_similarity_score_preserves_order_and_bounds(self) -> None:
        raw = torch.tensor(
            [[1.0, 0.8, -0.2], [0.8, 1.0, 0.1], [-0.2, 0.1, 1.0]]
        )
        scores = similarity_score_matrices({"value": raw}, "cosine")["value"]
        self.assertEqual(float(scores.diag().min()), 100.0)
        self.assertGreater(float(scores[0, 1]), float(scores[1, 2]))
        self.assertTrue(torch.all((scores >= 0.0) & (scores <= 100.0)))

    def test_distance_score_is_higher_for_smaller_distance(self) -> None:
        raw = torch.tensor([[0.0, 0.2], [0.2, 1.0]])
        scores = similarity_score_matrices(
            {"value": raw}, "mean_abs_diff"
        )["value"]
        self.assertGreater(float(scores[0, 0]), float(scores[0, 1]))
        self.assertGreater(float(scores[0, 1]), float(scores[1, 1]))

    def test_report_uses_schema_version_five(self) -> None:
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
            self.assertEqual(json_path.name, "same_layer_10.json")

        self.assertEqual(payload["schema_version"], 5)
        self.assertEqual(payload["comparison_type"], "between_models")
        self.assertEqual(
            payload["report_info"]["visualization_style"],
            "aligned_similarity_dashboard_v3",
        )
        self.assertTrue(payload["metric_info"]["symmetric"])
        self.assertIn("definition", payload["metric_info"])
        self.assertIn("closest_pair", payload["summary"]["input_layernorm"])
        self.assertIn("similarity_scores", payload)
        self.assertIn("score_summary", payload)
        self.assertEqual(
            payload["similarity_scores"]["input_layernorm"][0][0],
            100.0,
        )


if __name__ == "__main__":
    unittest.main()
