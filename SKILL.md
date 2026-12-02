# Maintaining the stereo CRF example

Read [SUMMARY.md](SUMMARY.md) and the [paper](https://arxiv.org/html/1612.01725)
before changing the algorithm or describing its relationship to the research.
Keep the original mean-field recurrence and its scalar-reference test in sync.
The CLI selects the calibrated preset. Use `--preset baseline` to reproduce the
earlier settings and `python3 calibrate_presets.py --out calibration.json` to
rerun the synthetic calibration. Hold-out cases are for evaluation after
selection. Estimate errors on the same visibility mask in both presets.
To rerun the external check, provide the official Middlebury archive to
`evaluate_middlebury.py`. Store the metric report with attribution. The
datasets stay at their source.

1. Run `python3 -m pip install -r requirements.txt`.
2. Run `python3 -m unittest -v`.
3. Run `python3 stereo_crf.py --out results` and open `results/index.html`.
4. With Matplotlib installed, run `python3 plot_comparison.py results` and
   update the shipped figure and exact metrics under `example/` if the default
   output changes.
5. Execute `Dense_CRF_Stereo.ipynb` from a local checkout. Colab reads the
   published `main` branch when a local source file is unavailable.

The site's interactive example can consume the `comparison.json` export.
RGB values are interleaved in row-major order. Disparity arrays are flattened
in the same order. A reference disparity of -1 marks an excluded pixel. Each
saved mode and iteration has its own disparity array and metrics measured
with that same mask. Coordinate any changes to this format with the website.

Preserve the distinction between this fixed-parameter example and the paper's
trained MC-CNN/Dense CRF system in all documentation. The MIT license applies
to the newly authored example files. Refresh SUMMARY.md after changing
behavior, settings or representative output.
