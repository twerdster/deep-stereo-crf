"""Small CPU example of dense Gaussian CRF refinement for rectified stereo."""

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np


def stereo_example(seed, noise):
    """Render two rectified RGB views of a foreground rectangle and background."""
    rng = np.random.default_rng(seed)
    height, width = 28, 56
    background_disparity, foreground_disparity = 2, 8

    # Both views sample the same reference texture in their overlapping regions.
    y, x = np.mgrid[:height, :width + background_disparity]
    background = (
        np.array([0.25, 0.43, 0.54])
        + (0.035 * np.sin(0.86 * x + 0.51 * y))[..., None]
        + rng.normal(0.0, 0.045, (height, width + background_disparity, 1))
    )
    rows, columns = slice(6, 23), slice(29, 49)
    foreground_y, foreground_x = np.mgrid[rows, columns]
    foreground = (
        np.array([0.71, 0.43, 0.26])
        + (0.027 * np.cos(0.73 * foreground_x - 0.78 * foreground_y))[..., None]
        + rng.normal(0.0, 0.041, (*foreground_x.shape, 1))
    )

    left = background[:, :width].copy()
    right = background[:, background_disparity:].copy()
    left[rows, columns] = foreground
    right_columns = slice(columns.start - foreground_disparity, columns.stop - foreground_disparity)
    right[rows, right_columns] = foreground

    disparity = np.full((height, width), background_disparity, dtype=np.int16)
    disparity[rows, columns] = foreground_disparity
    right_disparity = np.full((height, width), background_disparity, dtype=np.int16)
    right_disparity[rows, right_columns] = foreground_disparity
    reference_y, reference_x = np.mgrid[:height, :width]
    target_x = reference_x - disparity
    # A pixel outside the right image or hidden by foreground has no match.
    same_surface = right_disparity[reference_y, np.maximum(target_x, 0)] == disparity
    visible = (target_x >= 0) & same_surface

    for image in (left, right):
        image += rng.normal(0.0, noise, image.shape)
        np.clip(image, 0.0, 1.0, out=image)

    return left.astype(np.float32), right.astype(np.float32), disparity, visible


def box_sum(values, radius):
    """Sum the part of each square window that intersects the image."""
    side = 2 * radius + 1
    padded = np.pad(values, radius)
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return integral[side:, side:] - integral[:-side, side:] - integral[side:, :-side] + integral[:-side, :-side]


def matching_cost(left, right, maximum_disparity, radius=1, temperature=0.025):
    """Calculate mean absolute RGB patch difference for left disparity d."""
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    if left.ndim != 3 or left.shape != right.shape or left.shape[2] != 3:
        raise ValueError("Left and right inputs must have the same H×W×3 shape.")
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError("Stereo inputs must have finite values.")
    height, width, _ = left.shape
    if not 0 <= maximum_disparity < width or height == 0:
        raise ValueError("Disparity range must fit a nonempty stereo pair.")
    if radius < 0 or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Radius must be nonnegative and temperature must be positive.")

    unary = np.full((height, width, maximum_disparity + 1), np.inf, dtype=np.float32)
    for disparity in range(maximum_disparity + 1):
        difference = np.zeros((height, width))
        difference[:, disparity:] = np.abs(left[:, disparity:] - right[:, :width - disparity]).mean(axis=-1)
        available = np.zeros((height, width))
        available[:, disparity:] = 1
        counts = box_sum(available, radius)
        unary[:, disparity:, disparity] = (
            box_sum(difference, radius)[:, disparity:] / counts[:, disparity:] / temperature
        )
    return unary


def squared_distance(features):
    norm = np.einsum("ij,ij->i", features, features)
    return np.maximum(norm[:, None] + norm[None, :] - 2 * (features @ features.T), 0)


def normalized_gaussian(distance):
    """Use global mean-degree scaling to retain symmetric affinities."""
    kernel = np.exp(-0.5 * distance)
    np.fill_diagonal(kernel, 0)
    mean_degree = float(kernel.sum(axis=1, dtype=np.float64).mean())
    if mean_degree > 0:
        kernel /= mean_degree
    return kernel


def gaussian_kernels(guide, appearance_sigma, color_sigma, spatial_sigma):
    """Build zero-diagonal bilateral and spatial kernels for every pixel pair."""
    height, width, _ = guide.shape
    coordinates = np.indices((height, width), dtype=np.float32).reshape(2, -1).T
    position = squared_distance(coordinates)
    appearance_distance = position / appearance_sigma ** 2
    if color_sigma is not None:
        appearance_distance += squared_distance(guide.reshape(-1, 3)) / color_sigma ** 2
    appearance = normalized_gaussian(appearance_distance)
    spatial = normalized_gaussian(position / spatial_sigma ** 2)
    return appearance, spatial


def disparity_compatibility(labels):
    """Return the fixed initial compatibility from Eq. 9 of the paper."""
    displacement = np.abs(np.arange(labels)[:, None] - np.arange(labels))
    return np.where(displacement <= 4, -1.0 + 0.2 * displacement, 0.0).astype(np.float32)


def softmax(logits):
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def refinement_steps(
    unary,
    guide,
    *,
    iterations=5,
    appearance_weight=2.7,
    spatial_weight=0.6,
    appearance_sigma=5.0,
    color_sigma=0.17,
    spatial_sigma=1.8,
):
    """Yield per-pixel marginals at initialization and after each update.

    Positive infinity masks an impossible disparity. Every pixel needs a
    finite label. Pass color_sigma=None to disable color while keeping both
    spatial kernel bandwidths and weights fixed.
    """
    unary = np.asarray(unary, dtype=np.float32)
    guide = np.asarray(guide, dtype=np.float32)
    if unary.ndim != 3 or unary.size == 0 or guide.shape != (*unary.shape[:2], 3):
        raise ValueError("Expected nonempty H×W×D costs and matching H×W×3 guide.")
    if unary.shape[0] * unary.shape[1] > 4096:
        raise ValueError("The explicit all-pairs example supports at most 4,096 pixels.")
    if not np.isfinite(guide).all() or np.isnan(unary).any() or np.isneginf(unary).any():
        raise ValueError("The guide must be finite. Unary costs may contain positive infinity.")
    if not np.isfinite(unary).any(axis=2).all():
        raise ValueError("At least one valid disparity is required at every pixel.")
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("Iterations must be a nonnegative integer.")
    weights = (appearance_weight, spatial_weight)
    sigmas = (appearance_sigma, spatial_sigma) if color_sigma is None else (appearance_sigma, spatial_sigma, color_sigma)
    if not np.isfinite((*weights, *sigmas)).all() or min(weights) < 0 or min(sigmas) <= 0:
        raise ValueError("Kernel weights must be nonnegative and bandwidths must be positive.")

    # Center unary costs at each pixel for stable arithmetic without changing Q.
    unary = unary.reshape(-1, unary.shape[-1])
    unary = unary - unary.min(axis=1, keepdims=True)
    probabilities = softmax(-unary)
    yield probabilities.reshape(*guide.shape[:2], -1)
    if iterations == 0 or not any(weights):
        for _ in range(iterations):
            yield probabilities.reshape(*guide.shape[:2], -1)
        return

    appearance, spatial = gaussian_kernels(guide, appearance_sigma, color_sigma, spatial_sigma)
    appearance *= appearance_weight
    appearance += spatial_weight * spatial
    compatibility = disparity_compatibility(unary.shape[-1])
    for _ in range(iterations):
        neighborhoods = appearance @ probabilities
        pairwise_costs = neighborhoods @ compatibility.T
        probabilities = softmax(-unary - pairwise_costs)
        yield probabilities.reshape(*guide.shape[:2], -1)


def refine(unary, guide, **settings):
    """Return the last step of the mean-field recurrence."""
    for probabilities in refinement_steps(unary, guide, **settings):
        pass
    return probabilities


def disparity_colors(disparity, maximum_disparity, *, mask=None):
    """Use a common dark-blue-to-yellow scale for all disparity maps."""
    palette = np.array([[26, 22, 75], [47, 86, 153], [25, 155, 153], [124, 203, 117], [251, 232, 99]])
    rgb = np.stack(
        [np.interp(disparity / maximum_disparity, np.linspace(0, 1, len(palette)), v) for v in palette.T],
        axis=-1,
    ).astype(np.uint8)
    if mask is not None:
        rgb[~mask] = [52, 56, 65]
    return rgb


def write_png(path, rgb):
    """Write an RGB PNG using the Python standard library."""
    height, width, _ = rgb.shape

    def chunk(name, data):
        crc = zlib.crc32(name + data)
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", crc)

    rows = b"".join(b"\x00" + row.tobytes() for row in rgb)
    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )


def errors(prediction, truth, visible):
    absolute_error = np.abs(prediction[visible] - truth[visible])
    return {
        "mean_absolute_error_pixels": float(absolute_error.mean()),
        "bad_1_percent": float(100 * (absolute_error > 1).mean()),
        "bad_1_pixels": int((absolute_error > 1).sum()),
        "bad_3_percent": float(100 * (absolute_error > 3).mean()),
        "bad_3_pixels": int((absolute_error > 3).sum()),
    }


PANELS = (
    ("left", "Left image"),
    ("right", "Right image"),
    ("truth", "Known disparity"),
    ("local", "Local matching"),
    ("spatial", "Spatial CRF"),
    ("bilateral", "Spatial and appearance CRF"),
)


def write_report(outdir, report):
    panels = "\n".join(
        f'<figure><img src="{key}.png" alt="{label}"><figcaption>{label}</figcaption></figure>'
        for key, label in PANELS
    )
    rows = "\n".join(
        f"<tr><th scope=\"row\">{label}</th><td>{report['metrics'][key]['mean_absolute_error_pixels']:.2f}"
        f"</td><td>{report['metrics'][key]['bad_1_percent']:.1f}%"
        f"</td><td>{report['metrics'][key]['bad_3_percent']:.1f}%</td></tr>"
        for key, label in PANELS[3:]
    )
    width, height = report["image_size"]
    style = """
body { margin: 2rem auto; max-width: 68rem; padding: 0 1rem; color: #172034; font: 1rem/1.6 system-ui; }
h1 { line-height: 1.12; }
.grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,17rem),1fr)); gap: 1rem; }
figure { margin: 0; }
img { display: block; width: 100%; height: auto; image-rendering: pixelated; }
figcaption { padding-top: .35rem; }
table { border-collapse: collapse; }
th,td { padding: .5rem 1rem .5rem 0; text-align: left; border-bottom: 1px solid #d6deeb; }
"""
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dense CRF stereo example</title><style>{style}</style></head><body>
<main><h1>Dense CRF refinement on a synthetic stereo pair</h1>
<p>Local RGB patch costs propose candidate disparities. Mean-field updates then combine
those costs with evidence from pixels elsewhere in the left image. Preset: {report["preset"]}.</p>
<div class="grid">{panels}</div>
<p>Disparity maps share a scale from 0 px (dark blue) to {report["maximum_disparity"]} px
(yellow). Gray in the reference map marks pixels hidden or outside the right view.</p>
<h2>Error on the generated pair</h2>
<p>Scores use {report["visible_pixels"]} visible pixels from the {width} × {height}
pair. Bad-1 and Bad-3 are the shares with absolute disparity error greater than one pixel and three pixels, respectively.
The two CRF runs use the same spatial bandwidths and weights. The appearance-aware run also weights the wider kernel by RGB similarity.</p>
<table><thead><tr><th scope="col">Method</th><th scope="col">Mean absolute error
(px)</th><th scope="col">Bad-1</th><th scope="col">Bad-3</th></tr></thead><tbody>{rows}</tbody></table>
<p>This teaching example uses fixed CRF parameters and classical RGB patch costs.
The <a href="https://arxiv.org/abs/1612.01725">paper</a> uses trained matching costs and
evaluates on different datasets. <a href="metrics.json">Metrics and settings</a>.</p>
</main></body></html>
"""
    (outdir / "index.html").write_text(html, encoding="utf-8")


# Both presets use the same 3 × 3 data term and mean-field recurrence.
_USE_PRESET = object()
CRF_PRESETS = {
    "baseline": {"appearance_weight": 2.7, "appearance_sigma": 5.0, "color_sigma": 0.17},
    "calibrated": {"appearance_weight": 12.0, "appearance_sigma": 12.0, "color_sigma": 0.12},
}


def run_demo(
    outdir,
    *,
    seed=42,
    noise=0.065,
    iterations=5,
    preset="baseline",
    appearance_weight=None,
    spatial_weight=0.6,
    appearance_sigma=None,
    color_sigma=_USE_PRESET,
):
    if preset not in CRF_PRESETS:
        raise ValueError(f"Unknown CRF preset: {preset}")
    settings = dict(CRF_PRESETS[preset], iterations=iterations, spatial_weight=spatial_weight, spatial_sigma=1.8)
    if appearance_weight is not None:
        settings["appearance_weight"] = appearance_weight
    if appearance_sigma is not None:
        settings["appearance_sigma"] = appearance_sigma
    if color_sigma is not _USE_PRESET:
        settings["color_sigma"] = color_sigma
    outdir = Path(outdir)
    maximum_disparity = 10
    left, right, truth, visible = stereo_example(seed, noise)
    unary = matching_cost(left, right, maximum_disparity)
    local = unary.argmin(axis=-1)
    iterations_to_save = sorted({i for i in (0, 1, 3, 5, iterations) if i <= iterations})
    stages = {}
    final_predictions = {}
    for mode, sigma in (("spatial", None), ("bilateral", settings["color_sigma"])):
        steps = refinement_steps(unary, left, **{**settings, "color_sigma": sigma})
        stages[mode] = []
        for iteration, probabilities in enumerate(steps):
            if iteration in iterations_to_save:
                prediction = probabilities.argmax(axis=-1)
                stages[mode].append({
                    "iteration": iteration,
                    "disparity": prediction.ravel().tolist(),
                    "metrics": errors(prediction, truth, visible),
                })
        final_predictions[mode] = prediction
    report = {
        "preset": preset,
        "seed": seed,
        "rgb_noise_standard_deviation": noise,
        "image_size": [int(left.shape[1]), int(left.shape[0])],
        "maximum_disparity": maximum_disparity,
        "visible_pixels": int(visible.sum()),
        "occluded_or_out_of_view_pixels": int((~visible).sum()),
        "crf": settings,
        "patch_size_pixels": 3,
        "unary_temperature": 0.025,
        "metrics": {key: errors(a, truth, visible) for key, a in {"local": local, **final_predictions}.items()},
    }
    outdir.mkdir(parents=True, exist_ok=True)
    images = {
        "left": np.rint(left * 255).astype(np.uint8),
        "right": np.rint(right * 255).astype(np.uint8),
        "truth": disparity_colors(truth, maximum_disparity, mask=visible),
        "local": disparity_colors(local, maximum_disparity),
        "spatial": disparity_colors(final_predictions["spatial"], maximum_disparity),
        "bilateral": disparity_colors(final_predictions["bilateral"], maximum_disparity),
    }
    for key, rgb in images.items():
        write_png(outdir / f"{key}.png", np.repeat(np.repeat(rgb, 6, axis=0), 6, axis=1))
    (outdir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    comparison = {
        "preset": preset,
        "width": report["image_size"][0],
        "height": report["image_size"][1],
        "maximum_disparity": maximum_disparity,
        "visible_pixels": report["visible_pixels"],
        "left_rgb": images["left"].ravel().tolist(),
        "right_rgb": images["right"].ravel().tolist(),
        "truth": np.where(visible, truth, -1).ravel().tolist(),
        "stages": stages,
    }
    (outdir / "comparison.json").write_text(json.dumps(comparison, separators=(",", ":")) + "\n", encoding="utf-8")
    write_report(outdir, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"), help="Directory for HTML, PNG and JSON output.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.065, help="Independent RGB noise standard deviation.")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--preset", choices=tuple(CRF_PRESETS), default="calibrated",
                        help="CRF parameters for the synthetic example. Default: calibrated.")
    parser.add_argument("--appearance-weight", type=float, help="Override the preset’s appearance kernel weight.")
    parser.add_argument("--spatial-weight", type=float, default=0.6)
    parser.add_argument("--appearance-sigma", type=float, help="Override the preset’s appearance bandwidth in pixels.")
    parser.add_argument("--color-sigma", type=float, default=_USE_PRESET,
                        help="Override the preset’s bandwidth for RGB values scaled to [0, 1].")
    args = parser.parse_args()
    if args.seed < 0 or not np.isfinite(args.noise) or args.noise < 0:
        parser.error("Seed and noise must be nonnegative, and noise must be finite.")
    try:
        report = run_demo(
            args.out,
            seed=args.seed,
            noise=args.noise,
            iterations=args.iterations,
            preset=args.preset,
            appearance_weight=args.appearance_weight,
            appearance_sigma=args.appearance_sigma,
            spatial_weight=args.spatial_weight,
            color_sigma=args.color_sigma,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
