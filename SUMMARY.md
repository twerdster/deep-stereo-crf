# Status

This NumPy example supports *Deep Stereo Matching with Dense CRF Priors* by
Ron Slossberg, Aaron Wetzler, and Ron Kimmel. It generates a rectified stereo
pair and applies the paper's forward mean-field update with fixed initial
disparity compatibility from Eq. 9. The project page gives the paper's own
validation results separately.

Both presets use 3 × 3 RGB mean-absolute-difference patch costs with temperature
0.025 and five updates by default. Kernels are scaled by global mean degree,
exclude self-edges, and evaluate every pixel pair. The spatial-only experiment
switches off the color term in the wider kernel. The baseline remains the
default for the Python entry point `run_demo`. The CLI, notebook and website
example use the calibrated appearance kernel. Explicit options can override the
preset in the CLI or Python.

The calibrated appearance weight is 12.0, its spatial bandwidth is 12.0 px and
its RGB bandwidth is 0.12. The baseline uses 2.7, 5.0 px and 0.17. Both use a
spatial-only kernel with weight 0.6 and bandwidth 1.8 px. Selection minimized
Bad-3 on separate synthetic calibration scenes. The exact demo and held-out
scores and protocol are included under `example/`. Similar-colored surfaces
are a documented limitation of the calibrated preset. An independent check
uses 18 small crops from two Middlebury pairs and a fixed ground-truth
visibility proxy. See `example/middlebury_validation.json` for the exact
crop geometry, error counts and Tsukuba Bad-1 regression.

The 56 × 28 demo scores 1,410 visible pixels and excludes 158 occluded or
out-of-view pixels. Default exports are PNG panels, an HTML report, exact
JSON metrics, and row-major arrays for the 0, 1, 3 and 5 iteration comparisons.
See README for the CLI, notebook and validation commands.
