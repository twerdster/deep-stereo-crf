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
```

Open `results/index.html` in a browser. The output includes six PNG panels,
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
makes the local estimates ambiguous. The spatial and appearance-aware modes
use the same Gaussian weights and spatial bandwidths. The appearance-aware mode also puts greater weight on pixels with
similar left-view colors in the wider kernel.

| Default run | Mean absolute disparity error | Bad-1 |
| --- | ---: | ---: |
| Matching costs only | 2.21 px | 40.21% |
| Spatial CRF, 5 updates | 1.99 px | 36.81% |
| Appearance-aware CRF, 5 updates | 1.33 px | 27.80% |

Both metrics use the same visibility mask. Bad-1 is the share
with absolute disparity error greater than 1 px. The reference marks the 158
pixels excluded because their left-view surfaces are occluded or out of frame
in the right view. [Exact scores and settings](example/metrics.json)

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
