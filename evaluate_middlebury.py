"""Compare frozen CRF presets on crops from the official Middlebury archive."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from stereo_crf import matching_cost, refine


SOURCE = "https://vision.middlebury.edu/stereo/code/code/imagedirs.zip"
PROTOCOL = "https://vision.middlebury.edu/stereo/tr-2001-81.pdf"
DATASETS = {
    "Tsukuba": {
        "left": "scene1.row3.col3.ppm", "right": "scene1.row3.col4.ppm",
        "truth": "truedisp.row3.col3.pgm", "scale": 16, "max_disparity": 15, "ignore_border": 18,
    },
    "Venus": {
        "left": "im2.ppm", "right": "im6.ppm", "truth": "disp2.pgm", "scale": 8,
        "max_disparity": 19, "ignore_border": 10,
    },
}
CRF_BASELINE = dict(appearance_weight=2.7, appearance_sigma=5.0, color_sigma=.17,
                    spatial_weight=.6, spatial_sigma=1.8)
CRF_CALIBRATED = dict(appearance_weight=12.0, appearance_sigma=12.0, color_sigma=.12,
                      spatial_weight=.6, spatial_sigma=1.8)
ITERATIONS = 5
RADIUS = 1
TEMPERATURE = .025
SCORE_HEIGHT, SCORE_WIDTH = 24, 36
HALO = 8
FRACTIONS = (.20, .50, .80)
MASKS = ("nonocc_proxy", "all_known")


def image(archive, scene, name):
    raw = archive.read(f"imagedirs/{scene.lower()}/input/{name}")
    # Preserve every pixel byte after the raw PGM/PPM header delimiter.
    header = re.match(rb'(P[56])\n(?:#[^\n]*\n)*(\d+)\s+(\d+)\n(?:#[^\n]*\n)*255\n', raw)
    if header is None:
        raise ValueError(f"Unsupported image header in {scene}/{name}")
    magic, width, height = header.groups()
    shape = (int(height), int(width)) + ((3,) if magic == b"P6" else ())
    return np.frombuffer(raw[header.end():], np.uint8).reshape(shape)


def visibility_proxy(truth):
    height, width = truth.shape
    y, x = np.indices((height, width))
    projected = x - truth
    column = np.floor(projected + .5).astype(np.int64)
    covered = (truth > 0) & (projected >= 0) & (projected <= width - 1)
    correspondence = (y[covered], column[covered])
    front = np.full(truth.shape, -np.inf, np.float32)
    np.maximum.at(front, correspondence, truth[covered])
    visible = np.zeros_like(covered)
    visible[covered] = front[correspondence] <= truth[covered] + .5
    return visible


def statistics(prediction, truth, mask):
    error = np.abs(prediction[mask].astype(np.float64) - truth[mask])
    return dict(pixels=int(error.size), abs_sum=float(error.sum()),
                bad1=int((error > 1).sum()), bad3=int((error > 3).sum()))


def summarize(tiles):
    result = {}
    for method in ("baseline", "calibrated_crf"):
        result[method] = {}
        for mask in MASKS:
            stats = [tile["matches"][method][mask] for tile in tiles]
            count = sum(s["pixels"] for s in stats)
            result[method][mask] = dict(
                pixels=count, mae_pixels=sum(s["abs_sum"] for s in stats)/count,
                bad1_percent=100*sum(s["bad1"] for s in stats)/count,
                bad3_percent=100*sum(s["bad3"] for s in stats)/count,
            )
    return result


def evaluate_scene(archive, scene, files):
    left = image(archive, scene, files["left"]).astype(np.float32)/255
    right = image(archive, scene, files["right"]).astype(np.float32)/255
    truth = image(archive, scene, files["truth"]).astype(np.float32)/files["scale"]
    visible = visibility_proxy(truth)
    height, width = truth.shape
    dmax = files["max_disparity"]
    interior = np.s_[HALO:HALO+SCORE_HEIGHT, dmax+HALO:dmax+HALO+SCORE_WIDTH]
    tiles = []
    for fy, fx in product(FRACTIONS, repeat=2):
        x = round(fx*width) - SCORE_WIDTH//2
        y = round(fy*height) - SCORE_HEIGHT//2
        target = np.s_[y:y+SCORE_HEIGHT, x:x+SCORE_WIDTH]
        outer = np.s_[y-HALO:y+SCORE_HEIGHT+HALO, x-dmax-HALO:x+SCORE_WIDTH+HALO]
        costs = matching_cost(left[outer], right[outer], dmax,
                              radius=RADIUS, temperature=TEMPERATURE)
        matches = {}
        for name, settings in (("baseline", CRF_BASELINE), ("calibrated_crf", CRF_CALIBRATED)):
            probability = refine(costs, left[outer], iterations=ITERATIONS, **settings)
            prediction = probability.argmax(axis=-1)[interior]
            matches[name] = dict(
                nonocc_proxy=statistics(prediction, truth[target], visible[target]),
                all_known=statistics(prediction, truth[target], truth[target] > 0),
            )
        tiles.append(dict(x=x, y=y, matches=matches))
    return dict(files=files, shape=[height, width], tiles=tiles)


def evaluate(path):
    with ZipFile(path) as archive:
        datasets = {name: evaluate_scene(archive, name, files) for name, files in DATASETS.items()}
    return dict(
        source=SOURCE, archive_sha256=sha256(path.read_bytes()).hexdigest(),
        baseline_commit="6a9950d", crf_baseline=CRF_BASELINE, crf_calibrated=CRF_CALIBRATED,
        center_fractions=FRACTIONS, halo=HALO, score_shape=[SCORE_HEIGHT, SCORE_WIDTH],
        nonocc_definition=(
            "Approximate ground-truth visibility. Forward map x-d to nearest integer column; "
            "accept pixels at most 0.5 px behind the front disparity. Use the official scene "
            "margin and exclude unknown/out-of-frame points."
        ),
        datasets=datasets,
        summary={name: summarize(d["tiles"]) for name, d in datasets.items()},
        iterations=ITERATIONS,
        unary=dict(cost="mean absolute RGB difference", radius=RADIUS, temperature=TEMPERATURE,
                   rgb_scale_divisor=255),
        crop_definition=(
            "Score a 24-by-36 rectangle centered at each pair of fractions of image height "
            "and width, rounded to the nearest pixel. Inference sees 8 pixels of context on "
            "each side and max_disparity additional context on the left."
        ),
        metric_definition=(
            "Absolute disparity errors are measured in native pixels. Bad-1 and Bad-3 use "
            "strict thresholds. Summaries pool counts and absolute error sums within a scene."
        ),
        scope=(
            "Untuned comparison on deterministic interior crops of the Tsukuba and Venus "
            "image pairs. Calibration used synthetic scenes only. The visibility mask is a "
            "proxy derived from ground truth."
        ),
        protocol_reference=PROTOCOL,
        pooled_summary=summarize([tile for d in datasets.values() for tile in d["tiles"]]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded Middlebury imagedirs.zip")
    parser.add_argument("--out", type=Path, help="Save JSON here (default: print to stdout)")
    args = parser.parse_args()
    result = json.dumps(evaluate(args.archive), ensure_ascii=False, indent=2)
    if args.out is None:
        print(result)
    else:
        args.out.write_text(result + "\n")


if __name__ == "__main__":
    main()
