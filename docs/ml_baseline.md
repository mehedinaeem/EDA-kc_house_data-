# COCO-FreeView saliency baseline and evaluation

## Research scope

This is an inexpensive, reproducible **natural-photograph spatial saliency**
baseline. It does not generate scanpaths, infer comprehension, model students,
or establish that diagram redesign improves learning. It learns from real
recorded COCO-FreeView fixations, not webcam estimates or synthetic examples.
The [official COCO-FreeView page](https://sites.google.com/view/cocosearch/coco-freeview)
currently withholds its official test fixations. Our test set is an **internal
holdout from the released validation images**, not an official benchmark test.

## Reference implementation review

Inspected the supplied archive `Dataset/Scanpath_Prediction-master.zip`
(SHA256 `b4f80579b8949eefd18c0735d869bb6beb51016432a6f7c12380cf5c06ece380`)
and preserved extraction
`third_party/Scanpath_Prediction-master/Scanpath_Prediction-master/`.
Reviewed README, requirements, `train.py`, `dataset.py`, DCB extraction example,
hyperparameters, model/builder, environment, PPO/GAIL/trainer and metrics modules.
The new `docs/scanpath_reference_inventory.json` records hashes and imports for
all Python files, dependencies and bundled checkpoint identities.

The original [Yang et al. CVPR 2020 implementation](https://github.com/cvlab-stonybrook/Scanpath_Prediction)
uses target-conditioned inverse reinforcement learning/GAIL and PPO. Its
134-channel low/high-resolution dynamic contextual belief maps come from a
Detectron2 Panoptic FPN/ResNet50 network. The model expects target categories,
object bounding boxes and COCO-Search18 target-present/absent search labels;
its configured action lattice is 32×20 on 512×320 resized stimuli, six steps,
foveation and inhibition of return. Original recording coordinates were
1680×1050. This is a different objective from unconditional free viewing.

Dependency list is unpinned torch, torchvision, tqdm, tensorboard, numpy, scipy,
pillow, docopt and scikit-image; the extraction example additionally imports
Detectron2, has absolute author-machine paths and assumes CUDA. The training
entry point also selects CUDA directly. No compatible Detectron2 environment,
DCB tensors or target-search labels were supplied for this experiment.
Original dataset processing combines train/validation initial-fixation lookups;
that conditioning would need explicit protocol review before unconditional
held-out prediction. Its MultiMatch wrapper pads very short sequences with
artificial points; that is unsuitable for our no-fabrication policy and is not
used here.

Top-level code is MIT, copyright 2020 CVLab@StonyBrook. Reuse would require
retaining that notice. `irl_dcb/multimatch.py` separately attributes the
AdinaWagner implementation; its upstream license and bundled model/data rights
must be checked separately before extraction/redistribution. We do not assume
the top-level license covers every embedded asset.

**Reuse decision:** keep conceptual attribution, coordinate-scale awareness and
modular train/data/model/evaluation organization. No reference source or
checkpoints were copied, loaded or executed. Existing EduGaze validated loaders,
image identity matching, generic alignment conventions and visualization
principles are reused. The new small CNN, target builder and metrics are newly
implemented. PyTorch supplies maintained neural-network primitives. There is
no need to introduce Detectron2, torchvision or old RL dependencies.

## Dataset construction and leakage prevention

Source files are the previously verified official training/validation JSON and
4317 matched 1680×1050 stimulus photographs. Local JSON contains 665005 fixations
in 43048 scanpaths from ten recorded participants. The public website describes
a larger full dataset; do not confuse that total with the available download.

Preparation audits **all 4317** images before subsampling. Each image gets a byte
SHA256 and decoded-BGR-pixel SHA256. Exact pixel-identical aliases stay in one
group and only one canonical image is retained. Groups spanning publisher train
and validation partitions are excluded. The current audit found no such groups.
Names, hashes and full assignments are retained in `manifest.json`. Near-duplicate
scenes/crops/re-encodings that change pixels are not automatically detected;
semantic scene-level auditing remains a limitation, not a guarantee.

A seeded shuffle of participant IDs assigns six training, two validation and
two test participants. Official training images supply the train pool. Official
validation image groups are shuffled and halved into validation/test pools.
Image grouping precedes target generation. Only the participants assigned to a
split contribute to its targets; **cross-block measurements are discarded**.
Thus neither image identity nor participant identity occurs across used splits.
This deliberately sacrifices data to evaluate joint image/participant holdout.
No participant embedding or held-out label information enters the network.

Default seed 2026 groups:

| Split | Participants | Pilot images | Real fixation count |
| --- | --- | ---: | ---: |
| Train | 101, 108, 103, 104, 110, 105 | 512 | 46214 |
| Validation | 109, 116 | 96 | 2976 |
| Internal test | 107, 102 | 96 | 3221 |

Pilot limits are set before model fitting; full candidate assignments remain in
the manifest. Set a split's limit to 0 in a copied config to use its full pool.
Do not compare pilot results to full-dataset leaderboard numbers.

For each used image, the existing loader verifies source geometry; this pipeline
accepts only the correctly registered 1680×1050 stimuli. Coordinates are scaled
to a 128×80 grid, floor-binned and accumulated with multiplicity. Nonfinite or
outside coordinates are excluded with counts; missing duration does not discard
a coordinate. **Targets are fixation-count weighted, not duration weighted**.
All recorded ordinal positions, including the initial fixation, are retained.
A Gaussian with sigma 32 source pixels is scaled to network x/y resolution,
truncated at four sigma with zero exterior. The resulting map is L1 normalized;
no fixation or duration is invented. Sparse unsmoothed count maps are saved for
NSS. RGB images are area-resized with no augmentation/pretrained normalization.
Artifacts include RGB, density target and fixation-count arrays, source record
indices, participants, hashes and configuration. Prepared NPZ hashes are checked
before training/evaluation. Missing inputs fail instead of triggering fake data.

## Model and reproducibility

`AttentionCNN-v1`: RGB plus explicit x/y coordinates in [-1,1], then 5×5 stride-2
5→12 convolution/ReLU, 3×3 stride-2 12→24/ReLU, 3×3 24→24/ReLU, 1×1 24→1,
bilinear interpolation back to the target grid and spatial log-softmax.
**9361 parameters**, trained from scratch. Coordinate channels permit spatial
bias; good performance alone does not demonstrate image-content understanding.

Adam, learning rate 0.003, batch size 16, six epochs, no augmentation or scheduler.
The objective is mean image-wise cross entropy `-sum(target * log_prediction)`.
Each image has equal objective weight. Checkpoint selection minimizes mean
validation KL; test targets are not loaded by training. Uniform, fixed Gaussian
center (sigma 25% of each dimension, chosen a priori), and mean **training-only**
target-density priors are evaluated alongside the CNN.

Python/NumPy/Torch/DataLoader seeds and two CPU threads are fixed; deterministic
PyTorch algorithms are enabled and CUDA benchmarking disabled. Device `auto`
uses CUDA when available, otherwise CPU; no CUDA was available for the reported
run. Config, environment versions, manifest SHA256, training history, optimizer
state, best/last checkpoints and train prior are saved. `weights_only=True`
loads state-dict checkpoints; do not load untrusted models. Exact bitwise
reproducibility is only asserted for the tested CPU environment, not all library
versions or GPU devices. Repeating the actual data training yielded bit-identical
weights; evidence is `outputs/ml_cpu_pilot/reproducibility.json`.

## Metrics

Metrics are computed per image at **128×80**, then macro averaged over images.
These are transparent local implementations inspired by common [saliency
benchmark metrics](https://saliency.tuebingen.ai/evaluation.html), not an official
benchmark submission or its metric-specific optimized-map protocol.

- CC ↑: Pearson correlation between prediction and smoothed ground-truth map.
- NSS ↑: standardize predicted map with population standard deviation; average
  at actual binned fixation positions, weighting repeated observations equally.
- SIM ↑: `sum(min(P,Q))` after L1 normalization, in [0,1].
- KL ↓: `sum(Q*log((Q+1e-12)/(P+1e-12)))`, Q is recorded-fixation density.

Constant-map CC/NSS are mathematically undefined: output null, with `n_defined`
and `n_images`, rather than a fabricated zero. Zero/negative/nonfinite maps and
empty fixation counts are rejected. These scores depend on smoothing, resolution
and participant sampling; compare only this exact protocol. AUC/sAUC, scanpath
similarity, angular precision, statistical significance and learning outcomes
are not evaluated.

## Actual CPU pilot results

One fixed-seed run, six epochs, best epoch 6; measured training-loop time
7.26 seconds on this machine (excludes data preparation/evaluation/startup).
PyTorch 2.15.0+cpu, Python 3.14.4. Times are observations, not performance promises.

| Predictor | CC ↑ | NSS ↑ | SIM ↑ | KL ↓ |
| --- | ---: | ---: | ---: | ---: |
| CNN | 0.478406 | 1.662706 | 0.363272 | 1.312210 |
| Training spatial prior | 0.477816 | 1.767179 | 0.367963 | 1.329418 |
| Fixed center | 0.413947 | 1.392617 | 0.288534 | 1.537777 |
| Uniform | undefined | undefined | 0.178496 | 2.147933 |

**The CNN does not outperform the training prior on every metric.** Center bias,
sparse two-participant evaluation targets and the tiny low-resolution model limit
interpretation. No confidence interval, multi-seed result, significant advantage,
educational transfer or real-world effectiveness is claimed. Full precision,
image-level scores, standard deviations and defined counts are in
`outputs/ml_cpu_pilot_test/evaluation.json` and `per_image_metrics.csv`; those
machine-readable measurements govern if rounded values differ. Comparison PNGs,
16-bit peak-scaled display maps and probability NPY maps are saved for three test
images. PNG color scaling is per map; NPY values preserve probability mass.

## Reproduce

Use fresh output paths; commands refuse to replace experiments.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-ml.txt
export MPLCONFIGDIR=/tmp/edugaze-matplotlib
python -m edugaze.ml.experiment prepare \
  --root data/raw/coco_freeview \
  --config configs/ml/cpu_pilot.json \
  --out data/processed/ml_reproduction
python -m edugaze.ml.experiment train \
  --data data/processed/ml_reproduction \
  --config configs/ml/cpu_pilot.json \
  --out outputs/ml_reproduction
python -m edugaze.ml.experiment evaluate \
  --data data/processed/ml_reproduction \
  --checkpoint outputs/ml_reproduction/best.pt \
  --out outputs/ml_reproduction_test
```

Command-line inference on a photograph also exports explicitly labeled PNG,
probability NPY and provenance JSON:

```bash
python -m edugaze.ml.experiment predict \
  --checkpoint outputs/ml_cpu_pilot/best.pt \
  --image data/raw/coco_freeview/images/000000172319.jpg \
  --out outputs/reproduce_single_prediction
```

For GPU use, install the official [PyTorch build](https://pytorch.org/get-started/locally/)
matching your driver, copy the JSON config and set `device` to `cuda` or `auto`.
Do not promise CUDA reproducibility from CPU checks. Training and data dimensions,
seed and smoothing must agree. Model inference in the dashboard has its own
**Model predictions** page, checkpoint path, held-out photo selector or image
upload, overlay and PNG/NPY/JSON download. Missing dependencies/checkpoints are
shown without fake inference. Arbitrary uploaded diagrams are out of training
domain; predictions are exploratory and never become recorded fixations/AOI
statistics. Changing an input clears prior button-generated downloads.
