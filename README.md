# Dense CRF refinement for stereo

A small NumPy example accompanying *Deep Stereo Matching with Dense CRF Priors*
by Ron Slossberg, Aaron Wetzler, and Ron Kimmel. It generates a rectified stereo
pair, estimates disparity from local RGB patch costs, and shows how dense
conditional random field (CRF) updates change those estimates.
[Paper](https://arxiv.org/abs/1612.01725) ·
[Project page](https://twerdster.github.io/research/publications/deep-stereo/)

![Synthetic left and right inputs, known disparity, and three estimated disparity maps](example/comparison.png)

## Run the example

Install Python 3 and NumPy, then run from this directory.

```sh
python3 -m pip install -r requirements.txt
python3 stereo_crf.py --out results
python3 stereo_crf.py --preset baseline --out results-baseline
```

The CLI uses the calibrated preset by default. Open `results/index.html` in a
browser. The output includes six PNG panels,
`metrics.json` with the settings and scores, and `comparison.json` with the
image pixels and disparity maps at iterations 0, 1, 3, and 5. Set
`--iterations 0` to inspect the matching costs alone. Run
`python3 stereo_crf.py --help` for the seed, noise, and kernel controls.

[Open the notebook in Colab](https://colab.research.google.com/github/twerdster/deep-stereo-crf/blob/main/Dense_CRF_Stereo.ipynb)
or open `Dense_CRF_Stereo.ipynb` in a local Jupyter session with NumPy and
Matplotlib installed. The hosted notebook fetches `stereo_crf.py` from this
repository's `main` branch. A local checkout uses its local copy.

## What the comparison measures

The default 56 × 28 synthetic pair has a background at 2 px disparity, a
rectangle at 8 px, and 1,410 visible reference pixels. Independent RGB noise
makes the local estimates ambiguous. Within a preset, both CRF modes use the same weights and spatial bandwidths.
In the appearance-aware mode, the wider kernel also favors similar left-view
colors.

| Run on the demo pair | Mean absolute disparity error | Bad-1 | Bad-3 |
| --- | ---: | ---: | ---: |
| Matching costs only | 2.21 px | 40.21% | 28.79% |
| Original appearance-aware CRF | 1.33 px | 27.80% | 16.95% |
| Calibrated spatial-only CRF | 2.33 px | 46.38% | 36.95% |
| Calibrated appearance-aware CRF | 0.86 px | 25.25% | 8.09% |

The scores use the same 1,410 visible pixels. Bad-1 and Bad-3 count
errors greater than 1 and 3 pixels, respectively. [Exact demo scores](example/metrics.json)

## How the preset was selected

A bounded derivative-free search picked the settings with the lowest mean
Bad-3 on 40 calibration scenes. The search varied the wider kernel's weight
and bandwidths and the spatial kernel's weight. The selected preset changes
the appearance weight from 2.7 to 12.0, its spatial bandwidth from 5 to 12 px,
and its color bandwidth from 0.17 to 0.12 on RGB values scaled to [0, 1].

On 40 separate generated pairs, mean per-pair MAE fell from 0.681 to 0.422 px
and Bad-3 fell from 6.62% to 2.74%. MAE improved on 34 pairs. On the
low-contrast family, MAE rose from 0.459 to 0.607 px. Use the baseline preset
to compare both behaviors. The library entry point `run_demo` also defaults
to the baseline. [Calibration settings, split and scores](example/calibration.json)

A separate check used nine interior crops each from the Middlebury Tsukuba
and Venus pairs. Across 15,221 pixels selected by a fixed ground-truth
visibility proxy, pooled MAE fell from 0.516 to 0.388 px and Bad-3 fell from
2.92% to 1.12%. Tsukuba's Bad-1 rose from 4.30% to 4.73%. The two pairs were
held out from preset selection. [Crop geometry and exact scores](example/middlebury_validation.json)

Reproduce the synthetic calibration with
`python3 calibrate_presets.py --out calibration.json`. To repeat the two-pair
check, download Middlebury's [image archive](https://vision.middlebury.edu/stereo/code/code/imagedirs.zip)
and run `python3 evaluate_middlebury.py imagedirs.zip --out middlebury_validation.json`.

## Relationship to the paper

The example applies the paper’s forward mean-field update to the synthetic
pair. It scales each Gaussian kernel by its mean degree to preserve symmetry
and uses the fixed initial disparity compatibility from Section 4.3. Its
unary term uses 3 × 3 RGB patch differences.
The paper trains MC-CNN matching costs and CRF parameters and uses accelerated
filtering. Here the weights and bandwidths are fixed and every pixel pair is
evaluated explicitly, so memory grows quadratically with pixel count. The
example caps inputs at 4,096 pixels. Measured scores above are for the
generated scene. The paper reports its own KITTI and FlyingThings3D results.

Run `python3 -m unittest -v` to check disparity direction, visibility,
compatibility, the mean-field recurrence against a scalar reference, zero
weights, and exported metrics. To regenerate the labeled preview, install
Matplotlib and run `python3 plot_comparison.py results`.

The new example code and documentation are released under the [MIT License](LICENSE).
