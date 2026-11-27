# EduGaze

**EduGaze: An Eye-Tracking-Based Visual Attention Analysis Framework for Improving Educational Diagrams.**

A local Python research system for recorded gaze visualization, gaze/AOI analysis,
educational diagram studies, experimental webcam collection and a small PyTorch
saliency baseline. The title states the research objective: **learning improvement
and real-world effectiveness have not been demonstrated**.

Recorded human fixations, artificial examples, webcam model estimates and CNN
predictions remain separate. Natural-photograph COCO gaze is never represented
as student gaze on educational diagrams.

## Install and launch on Ubuntu

Use the existing checkout and environment:

```bash
cd /home/mehedinaeem/Desktop/Code/EduGaze
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://127.0.0.1:8501**. Keep that terminal running; Ctrl+C stops it.
Use the sidebar for dataset exploration, recorded-gaze visualization, statistics,
AOIs, exports, educational studies, webcam collection and **Model predictions**.
The interface handles absent datasets/dependencies/checkpoints with instructions.

For a checkout without a usable environment, install Ubuntu's `python3-venv`,
then run `python3 -m venv .venv` before activation. Do not replace an existing
working environment. Core code requires Python ≥3.10; the complete ML stack was
tested with Linux Python **3.14.4**. Choose a Python version supported by your
chosen PyTorch build (Python 3.11+ recommended for a fresh full installation).

Optional dependencies:

```bash
python -m pip install -r requirements-ml.txt    # official CPU PyTorch wheels
python -m pip install -r requirements-dev.txt   # optional Playwright browser tests
```

[requirements-tested.txt](requirements-tested.txt) records the exact tested
full environment, including ML and browser tooling. It is an environment snapshot,
not a promise that every historical Python version supports those exact pins.
For CUDA, install a matching build from [PyTorch's official instructions](https://pytorch.org/get-started/locally/).
No CUDA device was available for the measured experiment.

## Available data and recorded-gaze experiments

Local COCO-FreeView data contains 4317 verified photographs, 43048 recorded
scanpaths, 665005 fixations and ten participants. Durations are supplied;
fixation onsets/trial-start timing are not. TTFF therefore remains unavailable
for this source. The official release withholds test labels; see
[dataset documentation](docs/coco_freeview.md) and
[datasets/licensing](docs/datasets_and_licensing.md).

Data is local/ignored. For a fresh installation, the acquisition tool follows
verified official links:

```bash
python tools/download_coco_freeview.py --all-images
```

The publisher's HTTPS certificate failed verification during acquisition. If
that persists, the same publisher's HTTP endpoint is supported explicitly:
`python tools/download_coco_freeview.py --all-images --transport http`.
HTTP lacks transport authentication; the manifest records downloaded hashes and
provenance. No TLS-verification bypass or invented URL is used. Downloads require
roughly 2 GB of archives plus extracted images; do not redistribute raw data.

Use new destination names for each experiment to preserve previous outputs:

```bash
export MPLCONFIGDIR=/tmp/edugaze-matplotlib
python tools/verify_coco_freeview.py --image 000000128398.jpg \
  --out outputs/reproduce_real_data_check
python tools/visualize_coco_freeview.py --image 000000128398.jpg --participant 101 \
  --out outputs/reproduce_recorded_gaze
python tools/analyze_coco_freeview.py --image 000000128398.jpg \
  --out outputs/reproduce_gaze_aoi
```

These produce actual recorded-gaze scanpaths, count/duration-weighted heatmaps,
participant/trial statistics, rectangular AOI counts/transitions, CSV/JSON reports
and publication PNGs. Lines connect only consecutive valid fixation ordinals
within one participant/trial. Unknown durations/timing are never fabricated.
Read [visualization](docs/human_gaze_visualization.md),
[statistics/AOIs](docs/gaze_statistics_aoi.md) and
[dashboard](docs/research_dashboard.md).

## Educational research workflow

Open **http://127.0.0.1:8501/?workspace=education** or select **Educational study**.

1. Begin with the prominently labeled synthetic CNN-diagram demonstration to
   learn the interface. All four demo participants, 64 fixations and eight scores
   are artificial; none are research findings.
2. For an approved real study, upload original/redesigned PNG/JPG diagrams and
   import recorded student **fixation events** using the documented CSV template.
3. Specify measured display dimensions/content rectangles; file hashes and bounds
   validate coordinate registration. Metadata does not independently establish
   eye-tracker calibration accuracy.
4. Draw/edit rectangular AOIs and save annotations tied to the exact image/version.
5. Generate individual scanpaths and individual/pooled heatmaps; analyze regions
   and compare participants or paired original/redesigned trials.
6. Optionally import independently scored comprehension assessments. Exact trial
   keys and assessment identities are checked; missing outcomes stay missing.
7. Export tables, charts, annotations and research reports. Treat associations as
   exploratory; longer fixation does not imply greater understanding/difficulty.

```bash
python tools/analyze_educational_demo.py --out outputs/reproduce_SYNTHETIC_study
```

See [educational study schema and procedures](docs/educational_studies.md) and
header-only templates under `configs/educational/`. No real educational student
data or demonstrated learning benefit is bundled. Obtain institutional ethics
review and required consent/permission/assent before collection; keep participation
voluntary and protect pseudonymous data.

## Experimental webcam collection

Start the separate browser interface in another terminal:

```bash
source .venv/bin/activate
python -m edugaze.collection.server
```

Open **http://localhost:8520**. Explicit consent precedes camera access. The flow
provides calibration, held-out coarse validation, diagram viewing, anonymous IDs,
task controls, optional unscored questions and raw CSV/JSON download. Raw video
is not recorded by default. Model assets may require external network requests.

**This is a partial research prototype:** no real webcam accuracy was verified
in the available hardware environment. Raw estimated samples are not fixations;
fixation detection is intentionally deferred. JSON exports can be aligned and
examined with `tools/analyze_webcam_session.py`; its output is sample occupancy,
not fixation count/dwell time. See [webcam limitations, privacy and commands](docs/webcam_collection.md).
The separately vendored WebGazer component retains its GPL license.

## PyTorch baseline: reproduce actual training and evaluation

The newly implemented 9361-parameter RGB+coordinate CNN predicts **spatial
saliency**, not chronological scanpaths. Source reference review, split protocol,
target construction, metric definitions and caveats are in
[ML baseline documentation](docs/ml_baseline.md).

```bash
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
export MPLCONFIGDIR=/tmp/edugaze-matplotlib
python -m edugaze.ml.experiment prepare --root data/raw/coco_freeview \
  --config configs/ml/cpu_pilot.json --out data/processed/ml_reproduction
python -m edugaze.ml.experiment train --data data/processed/ml_reproduction \
  --config configs/ml/cpu_pilot.json --out outputs/ml_reproduction
python -m edugaze.ml.experiment evaluate --data data/processed/ml_reproduction \
  --checkpoint outputs/ml_reproduction/best.pt --out outputs/ml_reproduction_test
```

Exact decoded-image duplicates are grouped; both image identities and participant
IDs are disjoint across splits. Official train images supply training; official
validation images supply separate internal validation/test pools. Only each
split's assigned participants contribute targets. Count-weighted real fixations
are smoothed and normalized; synthetic/webcam records are excluded.

The measured CPU pilot used 512/96/96 images, 6/2/2 participants, six epochs and
128×80 targets; validation alone selected epoch 6. Repeating training produced
bit-identical CPU weights. Internal test means:

| Model | CC ↑ | NSS ↑ | SIM ↑ | KL ↓ |
| --- | ---: | ---: | ---: | ---: |
| CNN | 0.4784 | 1.6627 | 0.3633 | 1.3122 |
| Training spatial prior | 0.4778 | 1.7672 | 0.3680 | 1.3294 |
| Fixed center | 0.4139 | 1.3926 | 0.2885 | 1.5378 |
| Uniform | undefined | undefined | 0.1785 | 2.1479 |

The CNN is **not better than the training prior on every metric**. These are
single-seed pilot measurements on natural images with sparse held-out targets,
not official benchmark results or evidence of educational effectiveness.
Full metrics and three prediction/ground-truth examples are under
`outputs/ml_cpu_pilot_test/`; config/history/checkpoints under
`outputs/ml_cpu_pilot/`. In the dashboard select **Model predictions**. The default
checkpoint is this measured local run; alternatively enter your reproduction's
checkpoint/prepared-data paths. Prediction PNG/NPY/JSON exports retain model labels.

Command-line inference on a photograph also exports explicitly labeled PNG,
probability NPY and provenance JSON:

```bash
python -m edugaze.ml.experiment predict \
  --checkpoint outputs/ml_cpu_pilot/best.pt \
  --image data/raw/coco_freeview/images/000000172319.jpg \
  --out outputs/reproduce_single_prediction
```

## Tests

```bash
export MPLCONFIGDIR=/tmp/edugaze-matplotlib
python -m unittest discover -s tests -v
python -m pip check
```

Core tests work without torch; optional ML tests explicitly skip if it is absent.
Real-data checks require local source files; read the reported skips rather than
assuming absent data was tested. Optional Chrome/Chromium workflow tests require
an installed browser and `requirements-dev.txt`:

```bash
python tools/test_dashboard_browser.py --start-server --url http://127.0.0.1:8511 \
  --out outputs/reproduce_dashboard_browser
python tools/test_educational_browser.py --start-server --url http://127.0.0.1:8512 \
  --out outputs/reproduce_education_browser
python tools/test_prediction_browser.py --start-server \
  --out outputs/reproduce_prediction_browser
python tools/test_collection_browser.py
```

The collection test uses a **fake estimator**, explicitly labeled; it verifies
protocol controls, not eye-tracking accuracy. The prediction test uses an actual
trained local checkpoint and requires the default pilot/data paths to exist.
Test harnesses stop the servers they own. Check [feature status](docs/project_status.md)
for completed and incomplete capabilities and verification evidence.

## Repository structure

```text
src/edugaze/
  datasets/       COCO schema, image matching, explicit alignment
  visualization/  recorded-gaze scanpaths and density overlays
  analysis/       statistics, AOIs and reports
  education/      independent diagram studies, comparisons, artificial demo
  collection/     experimental consented browser estimation and raw import
  ml/             leakage-controlled data, PyTorch CNN, metrics, inference
  dashboard/      Streamlit interface reusing research modules
configs/          AOIs, study CSV templates, ML configurations
data/            raw / processed / synthetic and separate educational studies
Dataset/          preserved original archives
third_party/      unchanged extracted references (local/ignored)
outputs/          local reports, checkpoints and figures (ignored)
tests/            unit, integration and Streamlit AppTest
tools/            acquisition, experiment/report and browser-test entry points
docs/             architecture, methods, licenses, schemas, limitations
legacy/           preserved unrelated original project
```

See [system architecture](docs/system_architecture.md),
[datasets/licensing](docs/datasets_and_licensing.md),
[limitations and future work](docs/project_status.md), and the preserved
[pre-Phase-8 README](docs/history/README_before_phase8.md). Original archives,
raw data and valuable prior work were retained. The repository historically
tracks Windows virtual-environment files; new Linux environment files remain
ignored. No project-wide license or permission to redistribute research data
has been invented, and this phase does not publish or push the repository.
