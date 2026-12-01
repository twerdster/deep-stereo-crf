# Status

This repository contains a new CPU example supporting the Slossberg, Wetzler,
and Kimmel paper *Deep Stereo Matching with Dense CRF Priors*. It demonstrates
the forward refinement step on one generated stereo scene. Paper results are
maintained separately on the project page.

`stereo_crf.py` renders a 56 × 28 RGB stereo pair, constructs a 3 × 3
mean-absolute-difference cost volume, and compares local estimates with
spatial and appearance-aware dense CRF estimates. The kernels use global
mean-degree scaling and the fixed initial label compatibility from Eq. 9.
Mean-field iterations use current marginal probabilities and zero self-edges.
Spatial and appearance-aware runs differ in the RGB term of the wider kernel.
The synthetic scoring mask excludes 158 occluded or out-of-view pixels.

The default outputs are PNG panels, an HTML report, exact JSON metrics, and
row-major arrays for the 0, 1, 3, and 5 iteration comparisons. The example's
recorded mean absolute errors on 1,410 visible pixels are 2.2106382979 px,
1.9921985816 px, and 1.3276595745 px for local, spatial, and appearance-aware
estimates respectively. Bad-1 counts are 567, 519, and 392. The rendered
comparison and full settings are in `example/`.

Validation covers the independent scalar update, invalid disparity labels,
explicit visibility, compatibility, zero weight behavior, six output panels,
and JSON metric consistency. The notebook uses the same implementation as
the CLI. Six tests passed on Python 3.14.4 with NumPy 2.3.3 and on Python
3.12.7 with NumPy 2.0.2. The notebook ran from a clean local checkout on
Python 3.12.7 and produced the same JSON plus an inline plot. The zero-step
and alternate-configuration CLI runs also passed. See README for limits.
