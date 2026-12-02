"""Calibrate the Dense Stereo appearance kernel on generated rectified pairs."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np

from stereo_crf import (
    disparity_compatibility,
    matching_cost,
    normalized_gaussian,
    refine,
    softmax,
    squared_distance,
    stereo_example,
)

HEIGHT, WIDTH, LABELS = 28, 56, 11
ITERATIONS = 5
NOISE_LEVELS = (0.025, 0.05, 0.075, 0.10)
FAMILIES = ("original", "varied", "low-contrast", "two-objects", "thin")
CALIBRATION_SEED = 100
HELD_OUT_SEED = 500
WEIGHTS = (2.7, 5.0, 8.0, 12.0)
SPATIAL_WEIGHTS = (0.6, 1.8)
APPEARANCE_WIDTHS = (5.0, 8.0, 12.0)
COLOR_WIDTHS = (0.12, 0.17, 0.24)
METRICS = (
    "mean_absolute_error_pixels",
    "bad_1_percent",
    "bad_3_percent",
    "boundary_mean_absolute_error_pixels",
)


@dataclass(frozen=True)
class Settings:
    appearance_weight: float = 2.7
    spatial_weight: float = 0.6
    appearance_sigma: float = 5.0
    color_sigma: float = 0.17
    spatial_sigma: float = 1.8


BASELINE = Settings()


def varied_scene(seed, noise, family):
    """Render shifted planes and use surface identity to mask occluded pixels."""
    rng = np.random.default_rng(seed)
    base = np.array([0.24, 0.45, 0.56]) + rng.uniform(-0.08, 0.08, 3)
    background_disparity = int(rng.integers(1, 4))
    texture_scale = float(rng.uniform(0.035, 0.07))

    def texture(color, height, width, sigma, phase):
        rows, columns = np.indices((height, width), dtype=np.float32)
        oscillation = 0.038 * np.sin(0.72 * columns + 0.47 * rows + phase)
        return color + (oscillation + rng.normal(0, sigma, (height, width)))[..., None]

    background = texture(base, HEIGHT, WIDTH + LABELS, texture_scale, float(rng.uniform(0, 7)))
    left = background[:, :WIDTH].copy()
    right = background[:, background_disparity:background_disparity + WIDTH].copy()
    truth = np.full((HEIGHT, WIDTH), background_disparity, dtype=np.int16)
    left_owner = np.zeros((HEIGHT, WIDTH), dtype=np.int8)
    right_owner = np.zeros_like(left_owner)
    if family == "two-objects":
        closer = int(rng.integers(7, 11))
        rectangles = [
            (int(rng.integers(4, 7)), 3, int(rng.integers(12, 21)), 14, 25),
            (closer, 13, int(rng.integers(27, 35)), 11, 17),
        ]
    else:
        disparity = int(rng.integers(4, 11))
        row = int(rng.integers(3, 12))
        column = int(rng.integers(13, 31))
        height = int(rng.integers(9, 16))
        width = int(rng.integers(4, 9) if family == "thin" else rng.integers(13, 24))
        rectangles = [(disparity, row, column, height, width)]

    # Rectangles are ordered by increasing disparity, so nearer surfaces occlude farther ones.
    for owner, (disparity, row, column, height, width) in enumerate(rectangles, 1):
        if family == "low-contrast":
            color = base + rng.uniform(0.02, 0.08, 3) * np.array([1, 1, -1])
        elif owner == 1:
            color = np.array([0.67, 0.43, 0.30]) + rng.uniform(-0.08, 0.08, 3)
        else:
            color = np.array([0.38, 0.65, 0.27]) + rng.uniform(-0.08, 0.08, 3)
        pixels = texture(color, height, width, float(rng.uniform(0.024, 0.066)), float(rng.uniform(0, 7)))
        rows = slice(row, row + height)
        columns = slice(column, column + width)
        shifted = slice(column - disparity, column - disparity + width)
        left[rows, columns] = right[rows, shifted] = pixels
        truth[rows, columns] = disparity
        left_owner[rows, columns] = right_owner[rows, shifted] = owner

    rows, columns = np.indices(truth.shape)
    projected = columns - truth
    visible = (projected >= 0) & (right_owner[rows, np.maximum(projected, 0)] == left_owner)
    np.testing.assert_array_equal(left[visible], right[rows[visible], projected[visible]])
    for image in (left, right):
        image += rng.normal(0, noise, image.shape)
        np.clip(image, 0, 1, out=image)
    return left.astype(np.float32), right.astype(np.float32), truth, visible


@dataclass
class Case:
    family: str
    seed: int
    noise: float
    guide: np.ndarray
    unary: np.ndarray
    truth: np.ndarray
    visible: np.ndarray
    boundary: np.ndarray


def make_case(family, seed, noise):
    if family == "original":
        left, right, truth, visible = stereo_example(seed, noise)
    else:
        left, right, truth, visible = varied_scene(seed, noise, family)
    unary = matching_cost(left, right, LABELS - 1, radius=1, temperature=0.025)
    boundary = np.zeros_like(visible)
    horizontal = truth[:, 1:] != truth[:, :-1]
    vertical = truth[1:, :] != truth[:-1, :]
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    return Case(family, seed, noise, left, unary, truth, visible, visible & boundary)


def split(first_seed, screening=False):
    combinations = product(FAMILIES, NOISE_LEVELS, range(2))
    for index, (family, noise, replicate) in enumerate(combinations):
        if not screening or replicate == 0:
            yield make_case(family, first_seed + index, noise)


def scores(case, prediction):
    difference = abs(prediction - case.truth)
    error = difference[case.visible]
    return {
        "mean_absolute_error_pixels": float(error.mean()),
        "bad_1_percent": float((error > 1).mean() * 100),
        "bad_3_percent": float((error > 3).mean() * 100),
        "boundary_mean_absolute_error_pixels": float(difference[case.boundary].mean()),
    }


def aggregate(rows):
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}


def screen(candidates):
    """Reuse affinities across weights during screening."""
    coordinates = np.indices((HEIGHT, WIDTH), dtype=np.float32).reshape(2, -1).T
    position = squared_distance(coordinates)
    spatial = normalized_gaussian(position / BASELINE.spatial_sigma ** 2)
    compatibility = disparity_compatibility(LABELS)
    measurements = {settings: [] for settings in candidates}
    for case in split(CALIBRATION_SEED, screening=True):
        unary = case.unary.reshape(-1, LABELS)
        unary = unary - unary.min(axis=1, keepdims=True)
        initial = softmax(-unary)
        color = squared_distance(case.guide.reshape(-1, 3))
        appearances = {
            (width, sigma): normalized_gaussian(position / width ** 2 + color / sigma ** 2)
            for width, sigma in product(APPEARANCE_WIDTHS, COLOR_WIDTHS)
        }
        for settings in candidates:
            appearance = appearances[settings.appearance_sigma, settings.color_sigma]
            weights = settings.appearance_weight * appearance + settings.spatial_weight * spatial
            posterior = initial
            for _ in range(ITERATIONS):
                posterior = softmax(-unary - (weights @ posterior) @ compatibility.T)
            prediction = posterior.argmax(axis=1).reshape(HEIGHT, WIDTH)
            measurements[settings].append(scores(case, prediction))
    return {settings: aggregate(rows) for settings, rows in measurements.items()}


def production_scores(case, settings):
    posterior = refine(case.unary, case.guide, iterations=ITERATIONS, **asdict(settings))
    return scores(case, posterior.argmax(axis=-1))


def rank(measurements, primary):
    return sorted(
        measurements,
        key=lambda settings: (
            measurements[settings][primary],
            measurements[settings]["mean_absolute_error_pixels"],
        ),
    )


def calibrate():
    candidates = [
        Settings(weight, spatial, width, color)
        for weight, spatial, width, color in product(WEIGHTS, SPATIAL_WEIGHTS, APPEARANCE_WIDTHS, COLOR_WIDTHS)
    ]
    candidates = list(dict.fromkeys([BASELINE, *candidates]))
    screening = screen(candidates)
    # Retain the six best by each objective. Break Bad-3 ties with MAE.
    finalists = list(dict.fromkeys([
        BASELINE,
        *rank(screening, "bad_3_percent")[:6],
        *rank(screening, "mean_absolute_error_pixels")[:6],
    ]))
    full = {settings: [] for settings in finalists}
    for case in split(CALIBRATION_SEED):
        for settings in finalists:
            full[settings].append(production_scores(case, settings))
    calibration = {settings: aggregate(rows) for settings, rows in full.items()}
    selected = rank(calibration, "bad_3_percent")[0]

    # Measure held-out cases only after the selection is fixed.
    test_rows = {settings: [] for settings in (BASELINE, selected)}
    total_pixels = 0
    for case in split(HELD_OUT_SEED):
        total_pixels += int(case.visible.sum())
        for settings in test_rows:
            test_rows[settings].append({"family": case.family, **production_scores(case, settings)})
    demo = make_case("original", 42, 0.065)
    report = {
        "protocol": {
            "screened_configurations": len(candidates),
            "screening_pairs": 20,
            "screening_finalists_including_baseline": len(finalists),
            "calibration_pairs": 40,
            "calibration_seeds": [100, 139],
            "held_out_pairs": 40,
            "held_out_seeds": [500, 539],
            "held_out_visible_pixels": total_pixels,
            "families": FAMILIES,
            "noise_standard_deviations": NOISE_LEVELS,
            "images_width_height": [WIDTH, HEIGHT],
            "maximum_disparity_pixels": LABELS - 1,
            "iterations": ITERATIONS,
            "unary": "3×3 RGB mean absolute difference with temperature 0.025",
            "candidate_grid": {
                "appearance_weight": WEIGHTS,
                "spatial_weight": SPATIAL_WEIGHTS,
                "appearance_sigma": APPEARANCE_WIDTHS,
                "color_sigma": COLOR_WIDTHS,
                "spatial_sigma": [BASELINE.spatial_sigma],
            },
            "selection": (
                "Screen with 20 calibration pairs. Keep six finalists each by Bad-3 and MAE, "
                "plus the baseline. Select lowest Bad-3 across all 40 calibration pairs, "
                "with MAE breaking ties."
            ),
            "metrics": (
                "Average the per-image scores over the same visible masks. "
                "Bad-1 and Bad-3 are percentages of absolute errors strictly greater than "
                "1 and 3 pixels. Boundary MAE uses visible pixels adjoining known disparity changes."
            ),
        },
    }
    for name, settings in (("baseline", BASELINE), ("calibrated", selected)):
        rows = test_rows[settings]
        report[name] = {
            "parameters": asdict(settings),
            "calibration": calibration[settings],
            "held_out": aggregate(rows),
            "held_out_by_family": {
                family: aggregate([row for row in rows if row["family"] == family])
                for family in FAMILIES
            },
            "demo_seed_42": production_scores(demo, settings),
        }
    report["held_out_pairs_with_better_mae"] = sum(
        before["mean_absolute_error_pixels"] > after["mean_absolute_error_pixels"]
        for before, after in zip(test_rows[BASELINE], test_rows[selected])
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Path for the calibration report JSON.")
    args = parser.parse_args()
    report = calibrate()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
