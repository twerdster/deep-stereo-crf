"""Numerical and export checks for the synthetic stereo example."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stereo_crf import (
    disparity_compatibility,
    matching_cost,
    refine,
    refinement_steps,
    run_demo,
    stereo_example,
)


class StereoExampleTests(unittest.TestCase):
    def test_disparity_direction_and_invalid_labels(self):
        right = np.array([0.0, 0.2, 0.4, 0.7, 1.0], np.float32)[None, :, None].repeat(3, axis=2)
        left = np.zeros_like(right)
        left[:, 2:] = right[:, :-2]
        cost = matching_cost(left, right, maximum_disparity=2, radius=0)
        np.testing.assert_array_equal(cost[0, 2:].argmin(axis=1), [2, 2, 2])
        self.assertTrue(np.isinf(cost[0, :2, 2]).all())

    def test_visibility(self):
        left, right, disparity, visible = stereo_example(42, noise=0)
        y, x = np.nonzero(visible)
        np.testing.assert_array_equal(left[visible], right[y, x - disparity[visible]])
        self.assertEqual(int(visible.sum()), 1410)
        self.assertEqual(int((~visible).sum()), 158)

    def test_initial_compatibility(self):
        np.testing.assert_allclose(disparity_compatibility(7)[0], [-1, -.8, -.6, -.4, -.2, 0, 0])

    def test_mean_field_against_scalar_equation(self):
        unary = np.array([[[0.09, np.inf], [0.5, 0.1], [0.1, 0.4]]], np.float32)
        guide = np.array([[[0.1, 0.3, 0.4], [0.2, 0.3, 0.5], [0.7, 0.4, 0.1]]], np.float32)
        settings = dict(
            iterations=2, appearance_weight=1.1, spatial_weight=0.6,
            appearance_sigma=1.4, spatial_sigma=0.8, color_sigma=0.2,
        )
        def normalize(logits):
            exp = [math.exp(x) for x in logits]
            total = sum(exp)
            return [x / total for x in exp]

        q = [normalize([-float(cost) for cost in costs]) for costs in unary[0]]
        scaled_kernels = []
        for sigma, color in [(1.4, True), (0.8, False)]:
            kernel = np.zeros((3, 3), np.float64)
            for i in range(3):
                for j in range(3):
                    if i == j:
                        continue
                    spatial_distance = (i - j) ** 2 / sigma ** 2
                    color_distance = sum((float(a) - float(b)) ** 2 for a, b in zip(guide[0, i], guide[0, j])) / 0.2 ** 2
                    kernel[i, j] = math.exp(-0.5 * (spatial_distance + color * color_distance))
            scaled_kernels.append(kernel / (kernel.sum() / 3))

        for _ in range(2):
            combined = 1.1 * scaled_kernels[0] + 0.6 * scaled_kernels[1]
            updated_probabilities = []
            for i in range(3):
                logits = []
                for label, cost in enumerate(unary[0, i]):
                    contribution = sum(
                        combined[i, j] * q[j][other] * (-1 + 0.2 * abs(label - other))
                        for j in range(3) if j != i
                        for other in range(2)
                    )
                    logits.append(-cost - contribution)
                updated_probabilities.append(normalize(logits))
            q = updated_probabilities

        probabilities = refine(unary, guide, **settings)
        np.testing.assert_allclose(probabilities[0], q, atol=2e-7)
        np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-7)
        self.assertEqual(probabilities[0, 0, 1], 0)

    def test_no_op_at_zero_weights(self):
        left, right, _, _ = stereo_example(42, noise=0.065)
        unary = matching_cost(left, right, 10)
        steps = list(refinement_steps(unary, left, iterations=3, appearance_weight=0, spatial_weight=0))
        self.assertEqual(len(steps), 4)
        for probabilities in steps:
            np.testing.assert_array_equal(probabilities.argmax(axis=-1), unary.argmin(axis=-1))

    def test_demo_presets_and_color_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            baseline = run_demo(path / "baseline")
            calibrated = run_demo(path / "calibrated", preset="calibrated")
            color_off = run_demo(path / "color-off", preset="calibrated", color_sigma=None)
            self.assertEqual(baseline["metrics"]["local"], calibrated["metrics"]["local"])
            browser_data = json.loads((path / "calibrated" / "comparison.json").read_text())
            self.assertEqual(browser_data["preset"], "calibrated")
            self.assertEqual(baseline["metrics"]["bilateral"]["bad_1_pixels"], 392)
            self.assertEqual(calibrated["visible_pixels"], baseline["visible_pixels"])
            self.assertLess(calibrated["metrics"]["bilateral"]["bad_3_pixels"],
                            baseline["metrics"]["bilateral"]["bad_3_pixels"])
            self.assertEqual(color_off["metrics"]["bilateral"], color_off["metrics"]["spatial"])

    def test_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            run_demo(path)
            comparison = json.loads((path / "comparison.json").read_text())
            shape = (comparison["height"], comparison["width"])
            truth = np.array(comparison["truth"]).reshape(shape)
            mask = truth >= 0
            self.assertEqual(len(comparison["left_rgb"]), 3 * truth.size)
            self.assertEqual(len(comparison["right_rgb"]), 3 * truth.size)
            self.assertEqual(comparison["visible_pixels"], int(mask.sum()))
            for stage in comparison["stages"].values():
                self.assertEqual([item["iteration"] for item in stage], [0, 1, 3, 5])
                for item in stage:
                    disparity = np.array(item["disparity"]).reshape(shape)
                    error = np.abs(disparity[mask] - truth[mask])
                    self.assertEqual(item["metrics"]["bad_1_pixels"], int((error > 1).sum()))
                    self.assertEqual(item["metrics"]["bad_3_pixels"], int((error > 3).sum()))
                    self.assertAlmostEqual(item["metrics"]["mean_absolute_error_pixels"], float(error.mean()))
            initial_disparities = [steps[0]["disparity"] for steps in comparison["stages"].values()]
            self.assertEqual(*initial_disparities)
            self.assertTrue((path / "left.png").read_bytes().startswith(b"\x89PNG"))
            self.assertIn("one pixel", (path / "index.html").read_text())


if __name__ == "__main__":
    unittest.main()
