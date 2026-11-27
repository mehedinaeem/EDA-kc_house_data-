# EduGaze

### An Eye-Tracking-Based Visual Attention Analysis Framework for Improving Educational Diagrams

**EduGaze helps researchers examine how people look at diagrams:** which regions
receive attention, how viewers move between regions, and how those observations
relate to independently measured comprehension. It brings dataset validation,
gaze visualization, Area of Interest (AOI) analysis, educational study tools and
an experimental prediction baseline into one local Python application.

The framework supports research into diagram improvement. **It has not established
that a redesign improves learning.** The educational example is synthetic; the
measured machine-learning experiment uses natural photographs.

![EduGaze research workflow from defining stimuli to collecting observations, analyzing gaze and comparing measured outcomes](docs/images/research_workflow.png)

*Figure 1. Research workflow. Actual student observations and comprehension tests
are needed to study educational outcomes. COCO-FreeView and the synthetic demo
serve different, explicitly identified roles.*

**Start here:** [Run the dashboard](#3-install-and-run-on-ubuntu) ·
[See the walkthrough](#4-dashboard-walkthrough) ·
[Understand the methods](#6-how-the-analysis-works) ·
[Reproduce the baseline](#9-machine-learning-baseline-and-measured-results) ·
[Check the limitations](#12-limitations-and-next-research-steps)

## Contents

1. [Research problem and questions](#1-research-problem-and-questions)
2. [What is implemented](#2-what-is-implemented)
3. [Install and run on Ubuntu](#3-install-and-run-on-ubuntu)
4. [Dashboard walkthrough](#4-dashboard-walkthrough)
5. [Datasets and measurement provenance](#5-datasets-and-measurement-provenance)
6. [How the analysis works](#6-how-the-analysis-works)
7. [Educational study workflow](#7-educational-study-workflow)
8. [Experimental webcam collection](#8-experimental-webcam-collection)
9. [Machine learning baseline and measured results](#9-machine-learning-baseline-and-measured-results)
10. [Reproduce analyses and exports](#10-reproduce-analyses-and-exports)
11. [Testing and screenshot reproduction](#11-testing-and-screenshot-reproduction)
12. [Limitations and next research steps](#12-limitations-and-next-research-steps)
13. [Architecture and repository layout](#13-architecture-and-repository-layout)
14. [Documentation, references and licenses](#14-documentation-references-and-licenses)

## 1. Research problem and questions

Educational diagrams combine labels, components, arrows and visual groupings.
A researcher may want to know whether students inspect an important explanation,
follow an intended sequence, or repeatedly move between disconnected elements.
A diagram's appearance alone cannot answer these questions. Gaze measurements
provide observations of viewing behavior; comprehension tests provide a separate
measurement of learning performance.

EduGaze makes those observations inspectable and reproducible. It is intended
for diagram studies involving CNN architectures, computer networks, neural
networks, flowcharts, biology diagrams and other researcher-supplied stimuli.

The framework supports questions such as:

- **Coverage:** did participants look at an important labeled region?
- **Order:** which regions were visited first, and which transitions occurred?
- **Distribution:** was attention concentrated in particular diagram regions?
- **Design comparison:** how did the same participant's recorded behavior differ
  between original and redesigned versions?
- **Comprehension association:** how do recorded gaze statistics relate to actual
  scores from a specified assessment?

These questions require careful interpretation. A long fixation may reflect
reading, uncertainty, interest or other factors. It does not automatically mean
better understanding or greater difficulty. Associations between gaze and scores
are descriptive unless a suitable experimental design supports stronger claims.

## 2. What is implemented

| Phase | Implemented work | Result and boundary |
| --- | --- | --- |
| 1 · Foundation | Inspect archives/licenses; preserve existing work; organize modules, environment and tests | Existing repository retained; raw, processed and synthetic data separated |
| 2 · Real data | Parse real COCO-FreeView JSON; match photographs; validate coordinates; filter and export CSV | Recorded gaze on natural photographs, not educational diagrams |
| 3 · Visualization | Numbered participant scanpaths, duration display, individual/pooled Gaussian heatmaps, PNG export | Recorded data remains distinguishable from predicted maps |
| 4 · Statistics/AOIs | Fixation counts/durations, path distances, spatial distributions, rectangular regions and transitions | Missing timing is preserved; unsupported TTFF is not manufactured |
| 5 · Dashboard | Dataset explorer, participant controls, visual settings, charts and downloads | Functional local Streamlit research interface |
| 6 · Educational studies | Diagram upload, interactive AOIs, student fixation import, versions, comparisons and optional scores | Complete software workflow demonstrated with explicitly synthetic data |
| 7 · Webcam prototype | Consent, calibration, held-out checks, diagram task and timestamped raw estimates | Experimental; actual webcam accuracy and fixation detection remain unvalidated |
| 8 · ML baseline | Real-fixation targets, image/participant holdouts, PyTorch training, checkpoints, saliency metrics and inference UI | Actual CPU pilot completed on natural photographs; no educational transfer claim |

![Running EduGaze overview showing dataset statistics and research navigation](docs/images/dashboard_overview.png)

*Figure 2. Screenshot of the running local application. The overview summarizes
real COCO-FreeView records and explains timing availability. The sidebar opens
each research workspace.*

## 3. Install and run on Ubuntu

### Use the existing workspace

In a VS Code terminal:

```bash
cd /home/mehedinaeem/Desktop/Code/EduGaze
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLCONFIGDIR=/tmp/edugaze-matplotlib
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://127.0.0.1:8501**. Keep the terminal running while using the dashboard;
press **Ctrl+C** to stop the server. Do not run `streamlit_app.py` as a plain
Python script: it is a Streamlit entry point.

If the page does not load, inspect the terminal for an error, use the exact
address printed by Streamlit, and check the chosen port. If 8501 is occupied,
start with `--server.port 8502` and open `http://127.0.0.1:8502` instead.

### For a checkout without a working environment

From the repository root, create `.venv` only if it does not already exist:

```bash
sudo apt-get install python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Core code declares Python ≥3.10. The full tested environment uses Linux
**Python 3.14.4**, Streamlit **1.67.0**, NumPy **2.5.4**, Pandas **3.1.1**,
OpenCV **5.0.0** and Matplotlib **3.11.2**. Exact installed versions are recorded
in [requirements-tested.txt](requirements-tested.txt); those pins are specific
to the tested environment, not every supported Python version.

### Optional components

```bash
# Train/evaluate the baseline and enable the prediction page.
python -m pip install -r requirements-ml.txt

# Browser workflow checks and README screenshot capture.
python -m pip install -r requirements-dev.txt
```

The ML requirement uses official CPU PyTorch wheels. The measured pilot used
**PyTorch 2.15.0+cpu**; CUDA was unavailable. For GPU experiments, use the matching
build from [PyTorch's installation guide](https://pytorch.org/get-started/locally/).
Browser scripts also require installed Chrome/Chromium. Missing optional ML
packages or checkpoints produce an explanatory message in the interface.

## 4. Dashboard walkthrough

| Page | What to do | What to inspect or export |
| --- | --- | --- |
| **Overview** | Check available dataset records and coordinate/duration coverage | Dataset totals and measurement limitations |
| **Dataset explorer** | Find a photograph and inspect matched records | Original stimulus and registered fixation rows |
| **Gaze workspace** | Choose participant/trial and generate scanpath or heatmap | Fixation order, measured durations, smoothing/opacity settings, PNG |
| **Statistics** | Review participant and trial summaries | Counts, known durations, endpoint distances and spatial charts |
| **AOI analysis** | Load/edit rectangular regions and analyze | Region counts, durations, viewed flags and transitions |
| **Exports** | Prepare selected analysis artifacts | CSV, JSON, PNG and ZIP |
| **Educational study** | Upload diagrams and actual student events, or explore the labeled demo | AOI annotations, version/participant comparisons and reports |
| **Experimental webcam collection** | Follow the local collector launch command | Consent-first experimental raw estimation workflow |
| **Model predictions** | Load a local trained checkpoint and choose an image | Explicitly labeled predicted saliency and PNG/NPY/JSON export |

For real COCO data, follow:

**Select photograph → select participant → inspect scanpath → generate heatmap →
define AOIs → analyze → export.**

For an educational diagram, open **Educational study**. The demonstration works
even when COCO-FreeView has not been downloaded.

## 5. Datasets and measurement provenance

### Different sources answer different questions

| Data kind | Source and purpose | What it cannot establish |
| --- | --- | --- |
| **Recorded COCO fixations** | Real human observations on natural photographs; validate analysis modules and train the saliency baseline | How students look at an educational diagram |
| **Recorded educational fixations** | Researcher-imported, consented measurements for the exact diagram/version | Learning improvement without an appropriate outcome study |
| **Synthetic educational demo** | Artificial diagram events, timestamps and scores; explain and test the software | Any real student behavior or comprehension result |
| **Raw webcam estimates** | Browser model estimates with callback timestamps and calibration evidence | Ground-truth fixation events or small-region precision |
| **CNN predictions** | A model's estimated spatial saliency for an input image | Recorded gaze, participant identity, viewing order or understanding |

No real educational participant dataset is bundled. Synthetic records are never
relabeled as measurements; webcam samples are not admitted as fixation events;
model saliency does not become an observed participant scanpath.

### Local COCO-FreeView release

The verified local training/validation download contains:

| Item | Available locally |
| --- | ---: |
| Matched photographs | 4,317 |
| Recorded scanpaths | 43,048 |
| Recorded fixations | 665,005 |
| Participants | 10 |
| Verified stimulus canvas | 1,680 × 1,050 pixels |

The JSON includes image identifiers, participant identifiers, fixation coordinates
and measured durations. It does **not** supply observed fixation-onset and
trial-start timestamps, so COCO time-to-first-fixation is unavailable. The
publisher page describes a larger full dataset; its total is different from
this released local training/validation file.

Official source: [COCO-FreeView](https://sites.google.com/view/cocosearch/coco-freeview).
Reviewed acquisition details, hashes and exact links are in
[dataset documentation](docs/coco_freeview.md). The release documentation reviewed
for this project withholds the official test labels; the ML test below is an
internal holdout, not an official benchmark test.

```text
data/raw/coco_freeview/
├── fixations/COCOFreeView_fixations_trainval.json
├── images/                         # matched, verified stimulus photographs
├── archives/                       # original publisher image ZIPs
└── download_manifest.json
```

To acquire the available data on a fresh checkout:

```bash
python tools/download_coco_freeview.py --all-images
```

The publisher's HTTPS certificate failed verification during earlier acquisition.
If it still fails, the explicitly supported publisher HTTP transport is:

```bash
python tools/download_coco_freeview.py --all-images --transport http
```

HTTP lacks transport authentication. Downloaded hashes provide a local provenance
record, not independent proof of publisher authenticity. The code does not
silently disable TLS verification or invent file URLs. Allow approximately 2 GB
for archives plus space for extracted images and generated artifacts.

Raw photographs/fixations stay local under their source terms. The README's
visual demonstrations use the repository's own synthetic diagram assets; real
COCO screenshots here contain aggregate inventory/statistics rather than source
photographs. See [dataset and licensing review](docs/datasets_and_licensing.md).

## 6. How the analysis works

### 6.1 Validate and align coordinates

A gaze point is useful only when its coordinate system matches the displayed
stimulus. EduGaze checks the image identity, dimensions, trial/participant keys
and actual content rectangle. Image-space coordinates are computed from the
measured rendering geometry:

```text
x_image = (x_display - content_left) × image_width  / content_width
y_image = (y_display - content_top)  × image_height / content_height
```

![Illustrated display-to-image registration with a measured content rectangle and a worked coordinate conversion](docs/images/coordinate_alignment.png)

*Figure 3. Schematic coordinate example, not participant observations. A point
at (500, 340) in the illustrated display maps to (600, 360) in the image. Padding
is not guessed; outside or missing coordinates remain flagged.*

COCO's verified stimulus files already occupy the documented 1680×1050 canvas.
The loader refuses to silently stretch an unrelated original photograph. For
educational studies, diagram hashes bind observations and AOIs to the exact
uploaded stimulus. Browser webcam coordinates use CSS pixels; devicePixelRatio
must not be applied a second time to the measured CSS content rectangle.

### 6.2 Read a scanpath

A **fixation** is a supplied fixation event. A **scanpath** displays the sequence
of those events within one participant's trial:

- numbered points indicate original chronological fixation ordinals;
- lines connect consecutive valid ordinals within that trial;
- missing/invalid gaps and trial boundaries are not bridged;
- measured durations appear when supplied; missing durations stay unavailable.

![Numbered fixation scanpath generated from the explicitly synthetic CNN educational demonstration](docs/images/SYNTHETIC_scanpath.png)

*Figure 4. Live-generated **synthetic** example. Read the numbers as fixation
order and the duration table as supplied artificial durations. These positions
illustrate the renderer; no student was measured for this figure.*

### 6.3 Read an attention heatmap

A heatmap bins valid coordinates, smooths them with a configurable Gaussian and
overlays the result on the matching image. Two weighting choices are available:

| Weighting | Contribution from each usable event | Interpretation |
| --- | --- | --- |
| **Count** | One observation | Where recorded fixation events accumulate |
| **Duration** | Positive supplied milliseconds | Where measured fixation duration accumulates |

Sigma controls smoothing in image pixels; alpha controls overlay opacity.
Individual maps use one participant; pooled maps combine selected observations
without equal-participant balancing. Display colors are normalized to each
map's own peak: the same bright color on two figures does not establish equal
absolute dwell time.

![Gaussian attention heatmap on the explicitly synthetic educational diagram](docs/images/SYNTHETIC_heatmap.png)

*Figure 5. Live-generated **synthetic** heatmap from the educational demonstration.
Brightness shows relative density under the selected weighting. It is not a
prediction, a comprehension score or evidence that the highlighted region was
understood.*

### 6.4 Interpret gaze statistics

| Statistic | Calculation and availability |
| --- | --- |
| Total fixation count | Count supplied fixation events; report coordinate validity separately |
| Mean fixation duration | Mean of supplied positive durations; disclose missing values |
| Total fixation duration | Complete total only when every included duration is known; known subtotals are labeled separately |
| Saccade-distance proxy | Euclidean pixel displacement between consecutive valid fixation endpoints within one trial |
| Scanpath length | Sum eligible within-trial endpoint distances; incomplete coverage is reported |
| Spatial distribution | Registered fixation counts in a stated image grid |
| Time to first fixation | First eligible observed fixation onset minus observed trial start, only when timing/sequence checks pass |

![Statistics page showing actual recorded COCO fixation summaries and participant charts](docs/images/recorded_statistics.png)

*Figure 6. Real-data statistics screenshot for the selected natural photograph.
Pixel displacement is not continuous eye velocity or angular saccade amplitude.
The interface explicitly identifies unavailable onset timing.*

For the verified photograph `000000128398.jpg`, pooled recorded data contains
**148 fixations from 10 participants**, mean duration **283.94 ms**, total supplied
fixation duration **42,023 ms**, and within-trial endpoint path length
**32,174.35 px**. The duration total pools multiple trials; it is not one person's
elapsed viewing time. No TTFF value is derived from those durations.

### 6.5 Analyze an Area of Interest

An **AOI** is a researcher-defined region such as a label, process block or
network layer. EduGaze supports non-overlapping rectangles in registered image
pixels, using the following simple schema:

```csv
aoi_id,name,x,y,width,height
input,Input image,110,210,270,120
convolution,Convolution,710,170,270,120
```

This snippet is an illustrative subset of the synthetic original CNN diagram's
regions, not annotation ground truth for arbitrary images. JSON definitions are
also supported. Left/top edges are included and right/bottom edges are excluded:
`x ≤ point_x < x + width`, with the corresponding rule for y. Overlaps and
out-of-bounds regions are rejected.

Reports include fixation count, known/complete duration, percentage of fixations,
participant viewed/not-viewed flags, valid TTFF when available, and transitions
between distinct AOIs. Outside/invalid points interrupt direct transitions;
repeated fixations within one AOI do not form a cross-region transition.

## 7. Educational study workflow

Open **http://127.0.0.1:8501/?workspace=education** while Streamlit is running.
Two modes are available: an explicitly synthetic demonstration and a recorded
student study using your own approved observations.

### 7.1 Understand the example stimuli

The bundled CNN example contains the same four conceptual regions in two
layouts. It demonstrates version handling; it does not assert that the second
layout is educationally superior.

| Original synthetic diagram | Redesigned synthetic diagram |
| --- | --- |
| ![Original artificial CNN diagram with components distributed across the image](docs/images/SYNTHETIC_diagram_original.png) | ![Alternative artificial CNN diagram with components arranged horizontally](docs/images/SYNTHETIC_diagram_redesigned.png) |

*Figure 7. Repository-generated educational stimuli. The demo includes four
artificial participants, 64 artificial fixation events and eight artificial
assessment scores. None are observations of real students.*

### 7.2 Prepare a real study

1. **Plan and obtain review.** Define the research question, recruitment,
   counterbalancing, assessment instrument, exclusions and privacy safeguards.
2. **Upload stimuli.** Supply original/redesigned PNG/JPG diagrams with stable
   diagram IDs. Retain the exact files because SHA256 identifies each version.
3. **Import actual fixation events.** Use the educational CSV schema rather than
   COCO JSON or raw webcam sample CSV.
4. **Register coordinates.** Supply observed canvas dimensions and the actual
   rendered content rectangle, or use verified image-pixel coordinates.
5. **Draw and save AOIs.** Use the plot's rectangle selector, table editor or
   annotation import. Corresponding logical IDs should identify the same concept
   across versions. Saved educational annotations bind to the image hash.
6. **Visualize and analyze.** Select a student/trial, generate scanpaths and maps,
   inspect regions, and compare matched participants and diagram versions.
7. **Join actual assessments.** Import optional independently scored outcomes.
   The pipeline checks exact trial keys and assessment identities/scales.
8. **Export with provenance.** Download CSV/JSON tables, figures, annotations and
   the study bundle. Preserve exclusions and missing-data coverage in reporting.

![Educational study dashboard with the synthetic diagram and user-defined AOI controls](docs/images/educational_aoi_dashboard.png)

*Figure 8. Actual running educational interface in **synthetic demo** mode.
Regions are defined interactively and can be saved for the exact diagram version.*

### 7.3 Student fixation and comprehension schemas

The complete header-only templates are provided in:

- [student_gaze_template.csv](configs/educational/student_gaze_template.csv)
- [comprehension_template.csv](configs/educational/comprehension_template.csv)

| Field group | Main fields and purpose |
| --- | --- |
| Study/trial identity | `study_id`, `diagram_id`, `version`, `participant_id`, `trial_id` |
| Provenance | `data_origin` (`recorded_student` or `synthetic_demo`), `diagram_sha256` |
| Fixation sequence | Zero-based `fixation_index`, `x`, `y` |
| Coordinate system | `coordinate_space` (`image_pixels` or `display_pixels`) |
| Observed rendering | `canvas_width`, `canvas_height`, `content_x`, `content_y`, `content_width`, `content_height` |
| Optional timing | `duration_ms`, `fixation_onset_ms`, `trial_start_ms`; leave genuinely unknown fields blank |
| Optional assessment | Matching study/trial identity and hash, `assessment_id`, actual `score`, positive `max_score` |

The importer rejects mismatched hashes, duplicate fixation ordinals and mixed
provenance. Format validation cannot prove that observations were actually
collected or that a device was accurate; those require study records and
independent calibration/validation.

### 7.4 Compare versions responsibly

Repeated trials are summarized within participants before participant-level
comparisons. Paired original/redesigned comparisons use participants with both
versions. Pixel-path deltas are withheld when image dimensions differ. Assessment
joins require the correct trial and instrument; unknown outcomes remain missing.

![Synthetic participant and version comparisons in the running research dashboard](docs/images/educational_comparison_dashboard.png)

*Figure 9. **Synthetic** comparison example. The tables and chart illustrate
paired analysis and export; they are not evidence that a layout improves learning.*

The score-association workflow can calculate descriptive Pearson correlations
when there are enough independent matched observations and nonconstant values.
It does not create comprehension scores from gaze or establish causality. See
[educational study methods](docs/educational_studies.md) for the full schema,
aggregation rules, annotation format and replacement of the demo with real data.

## 8. Experimental webcam collection

The separate collector lets an approved volunteer view a diagram while a browser
model estimates gaze. Launch it in another terminal:

```bash
cd /home/mehedinaeem/Desktop/Code/EduGaze
source .venv/bin/activate
python -m edugaze.collection.server
```

Open **http://localhost:8520**. The server binds loopback and exposes static
files, not a participant-data upload endpoint. Camera/model initialization starts
only after the user supplies the study reference and explicit consent.

![Webcam collector consent page before any webcam access is requested](docs/images/webcam_consent_dashboard.png)

*Figure 10. Live collector screenshot **before consent**. No camera access was
requested for this documentation capture, and no webcam video or real participant
record was created.*

The implemented flow is:

**Study information and consent → enable camera → nine-point calibration →
held-out validation → display diagram → start/stop task → optional question →
export raw CSV/JSON.**

Calibration uses five clicks at each target. Validation uses five held-out
locations without model training. The current coarse prototype gate requires
sufficient observations at every target and a stated within-radius fraction;
its radius is 10% of the smaller viewport dimension. The report includes median
and p90 CSS-pixel errors. Passing this gate does not establish small-AOI accuracy.

Exports contain anonymous participant/session identifiers, callback timestamps,
raw estimates, task boundaries, image hash/rendering geometry and validation
information. Questions are optional text responses and are **not automatically
scored**. The application does not record or upload raw webcam video. Model
assets may require external network requests after consent.

**Current limitation:** no real webcam accuracy was measured in the available
hardware environment. Automated tests use an explicitly fake estimator to check
the software flow. Raw estimates remain separate from derived fixations; no
fixation detector is implemented. Sampling gaps, head movement, lighting and
drift require independent assessment. Small diagram regions may be smaller than
the spatial error. See [webcam methods and limitations](docs/webcam_collection.md).

## 9. Machine learning baseline and measured results

### 9.1 Prediction objective

The PyTorch baseline predicts a **spatial saliency distribution on a natural
photograph**. It is not a chronological scanpath generator. Recorded-fixation
maps serve as ground truth only for the matching held-out real images.

```text
Real training photograph ──→ resized RGB + x/y coordinate channels ──→ small CNN
                                                                         │
                                                                         ▼
Real training fixations ──→ count-based Gaussian target ──→ cross-entropy loss

Validation images/participants select the checkpoint.
Separate internal test images/participants provide final measured metrics.
```

The architecture has **9,361 trainable parameters**: RGB plus coordinate inputs,
three feature convolutions and a 1×1 output head, followed by interpolation and
spatial log-softmax. It trains from scratch without reference pretrained weights.
Coordinate channels let the model learn spatial bias; a favorable score does not
by itself demonstrate semantic image understanding.

### 9.2 Split protocol and real ground truth

Both image identity and participant identity are disjoint across used splits.
Preparation audits all 4,317 decoded images for exact pixel-identical aliases;
aliases remain in one group. Near-duplicate scenes/crops that change pixels are
not automatically detected.

Official training images supply the training pool. Released validation images
are divided into internal validation/test pools. Only each split's assigned
participants contribute to its targets; cross-block observations are discarded.
The source provides no public official test labels in the reviewed release.

| Pilot split | Images | Assigned participants | Recorded target fixations |
| --- | ---: | --- | ---: |
| Training | 512 | 101, 108, 103, 104, 110, 105 | 46,214 |
| Validation | 96 | 109, 116 | 2,976 |
| Internal test | 96 | 107, 102 | 3,221 |

Targets count real fixation events, preserve multiplicity, apply Gaussian sigma
**32 source-image pixels**, and normalize to unit mass at **128×80**. They are
count-weighted, not duration-weighted. First fixations are retained. Invalid
coordinates are excluded with coverage records; no synthetic educational or raw
webcam events enter this dataset.

### 9.3 Actual CPU pilot

The existing recorded pilot used seed **2026**, Adam, learning rate **0.003**,
batch size **16** and **six epochs**. Validation KL selected epoch **6**.
Training-loop time on that machine was **7.26 s**, excluding preparation,
startup and evaluation. Repeating the real-data run produced bit-identical CPU
model weights in the tested environment. GPU and cross-version reproducibility
are not inferred from that check.

| Predictor | CC ↑ | NSS ↑ | SIM ↑ | KL ↓ |
| --- | ---: | ---: | ---: | ---: |
| CNN | 0.4784 | 1.6627 | 0.3633 | 1.3122 |
| Training spatial prior | 0.4778 | 1.7672 | 0.3680 | 1.3294 |
| Fixed center | 0.4139 | 1.3926 | 0.2885 | 1.5378 |
| Uniform | undefined | undefined | 0.1785 | 2.1479 |

![Measured CC, NSS, SIM and KL results comparing the CNN with training-prior, fixed-center and uniform baselines](docs/images/measured_saliency_metrics.png)

*Figure 11. Actual image-wise mean metrics on 96 internal test images. Uniform-map
CC/NSS are undefined, not zero. This is a single-seed natural-photo pilot, not an
official leaderboard result or an educational outcome experiment.*

**Interpretation:** the CNN has lower KL than the training prior, while the prior
has higher NSS and SIM. The baseline does not win on every metric. Center bias,
low resolution and sparse two-participant held-out targets constrain the result.

| Metric | What it measures |
| --- | --- |
| **CC** | Pearson correlation with the smoothed recorded-fixation map; higher is better |
| **NSS** | Standardized predicted saliency at unsmoothed fixation locations, retaining observation multiplicity; higher is better |
| **SIM** | Overlap of normalized probability maps; higher is better |
| **KL** | Divergence from recorded-fixation density to predicted probability; lower is better |

Metrics are evaluated per image at 128×80 and then macro averaged. Constant maps
have undefined CC/NSS; reports include defined counts rather than fabricating
values. See [full methods](docs/ml_baseline.md) and the committed
[measured result record](docs/ml_pilot_results.json) for precise values,
standard deviations, environment and artifact hashes.

### 9.4 Run inference in the dashboard

Open **Model predictions**, supply a trusted local EduGaze checkpoint and choose
a held-out photograph or upload an image. Download the labeled PNG, probability
NPY array and provenance JSON. Model outputs never replace observed human data.

![Saliency overlay exported by the running dashboard using the trained natural-photo model on a synthetic educational diagram](docs/images/model_prediction_SYNTHETIC_input.png)

*Figure 12. Model output exported by the live dashboard using the trained model
and an owned **synthetic diagram**. This is an **unvalidated out-of-domain prediction**; no
educational ground truth is available for it and no score is claimed for it.
The output retains its model-prediction label without redistributing source photographs.*

### 9.5 Reproduce training and evaluation

Use fresh destination names to preserve existing experiments:

```bash
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
export MPLCONFIGDIR=/tmp/edugaze-matplotlib

python -m edugaze.ml.experiment prepare \
  --root data/raw/coco_freeview \
  --config configs/ml/cpu_pilot.json \
  --out data/processed/ml_readme_reproduction

python -m edugaze.ml.experiment train \
  --data data/processed/ml_readme_reproduction \
  --config configs/ml/cpu_pilot.json \
  --out outputs/ml_readme_reproduction

python -m edugaze.ml.experiment evaluate \
  --data data/processed/ml_readme_reproduction \
  --checkpoint outputs/ml_readme_reproduction/best.pt \
  --out outputs/ml_readme_reproduction_test
```

The experiment saves configuration, source/artifact hashes, environment,
training/validation history, best/last state-dict checkpoints, optimizer state,
training-only prior, per-image metrics and example prediction/ground-truth maps.
Training never loads test targets; validation selects the checkpoint. The
separately invoked evaluator reads test labels.

To run standalone inference with the already available local pilot:

```bash
python -m edugaze.ml.experiment predict \
  --checkpoint outputs/ml_cpu_pilot/best.pt \
  --image data/raw/coco_freeview/images/000000172319.jpg \
  --out outputs/readme_single_prediction
```

Change the config in a copy for a new experiment. A split limit of `0` selects
its full candidate pool; keep preparation/training seed, image size, smoothing
and limits consistent. `device: "auto"` selects CUDA only when available.

## 10. Reproduce analyses and exports

From the activated repository environment, use a fresh output directory for
each command. The scripts refuse to replace an existing experiment directory.

```bash
export MPLCONFIGDIR=/tmp/edugaze-matplotlib

# Check a real photograph and its recorded fixations.
python tools/verify_coco_freeview.py --image 000000128398.jpg \
  --out outputs/readme_real_data_check

# Render recorded-human scanpaths and heatmaps.
python tools/visualize_coco_freeview.py --image 000000128398.jpg --participant 101 \
  --out outputs/readme_recorded_gaze

# Analyze real fixation statistics and illustrative AOIs for this photograph.
python tools/analyze_coco_freeview.py --image 000000128398.jpg \
  --out outputs/readme_gaze_aoi

# Produce the explicitly artificial educational study report.
python tools/analyze_educational_demo.py \
  --out outputs/readme_SYNTHETIC_study
```

Real-data photo figures stay in local `outputs/`; the README's embedded
educational figures are separately labeled synthetic. Typical exports include:

| Format | Contents |
| --- | --- |
| CSV | Registered records; participant/trial statistics; AOI counts and transitions; matched comparisons |
| JSON | Provenance, configuration, timing availability, annotations and research reports |
| PNG | Scanpaths, heatmaps, AOI overlays, charts and model overlays |
| NPY | Model probability arrays with quantitative values preserved |
| ZIP | Selected analysis/study artifacts and supporting metadata |

For a future real webcam session, retain its JSON and exact uploaded stimulus
in private storage, then run:

```bash
python tools/analyze_webcam_session.py \
  data/educational/webcam/webcam_raw_session.json \
  /path/to/exact_uploaded_diagram.png \
  --out outputs/private_webcam_analysis
```

This produces aligned **raw-sample occupancy** and sampling diagnostics, not
fixation counts, dwell time or comprehension estimates.

## 11. Testing and screenshot reproduction

### Verification performed for this illustrated guide

On **27 November 2026**, the application was launched locally and the complete
Python suite ran successfully: **98 tests passed**. `python -m pip check` reported
no broken requirements. The README capture script exercised the running
Streamlit views, generated synthetic scanpath/heatmap downloads, ran real model
inference on the synthetic diagram and captured the collector's consent page
without requesting camera access.

The screenshots are browser captures, not interface mockups. Explanatory diagrams
are generated from repository code. The metric chart reads the measured pilot
JSON; the documentation update did not invent a new training run or new outcomes.
Image provenance and hashes are recorded in
[docs/images/manifest.json](docs/images/manifest.json).

```bash
export MPLCONFIGDIR=/tmp/edugaze-matplotlib
python -m unittest discover -s tests -v
python -m pip check
```

Tests cover parser errors, matching/registration, coordinate boundaries, missing
values, trial gaps, timing checks, AOI membership/transitions, exports, saliency
formulas, data leakage, deterministic training, checkpoint inference and
Streamlit workflows. Optional ML tests skip explicitly if torch is absent;
real-data checks depend on local files. Always inspect the run's skipped-test
summary before claiming full coverage in a different environment.

### Browser workflow checks

Install Chrome/Chromium and `requirements-dev.txt`, then run:

```bash
python tools/test_dashboard_browser.py --start-server --url http://127.0.0.1:8511 \
  --out outputs/readme_browser_recorded_gaze
python tools/test_educational_browser.py --start-server --url http://127.0.0.1:8512 \
  --out outputs/readme_browser_education
python tools/test_prediction_browser.py --start-server \
  --out outputs/readme_browser_prediction
python tools/test_collection_browser.py
```

The collection browser check substitutes an explicitly **fake estimator** to
test consent/calibration/task/export controls. It does not measure camera
accuracy. The prediction browser test uses the real local trained checkpoint.
Test harnesses stop the servers they own.

### Regenerate documentation images

The capture script requires local COCO files, the default pilot checkpoint,
the synthetic demo and an installed browser:

```bash
python tools/capture_readme_screenshots.py --start-server \
  --out outputs/readme_new_capture
python tools/build_readme_figures.py --captures outputs/readme_new_capture \
  --out /tmp/edugaze-readme-images-preview
```

The second command creates an inspectable preview with scientific diagrams,
measured metric charts and copied screenshots. Both commands require fresh
output paths. The checked-in `docs/images/` assets remain available when ignored
raw datasets and experiment outputs are absent in a fresh clone.

## 12. Limitations and next research steps

| Limitation | What a stronger study needs |
| --- | --- |
| No real educational student study is bundled | Ethics-approved collection with actual gaze events and independent comprehension assessments |
| Viewing is not understanding | Prespecified hypotheses, valid outcome instruments, appropriate comparison/control conditions |
| Webcam precision/drift is unverified | Real-device accuracy tests, sampling/dropout analysis, post-task validation and error-aware AOIs |
| No webcam fixation detector | A documented and validated detector with temporal-quality gates before fixation/AOI statistics |
| Small natural-photo ML pilot | Larger pools, multiple seeds/participant folds, uncertainty estimates and independent test data |
| Strong spatial-prior baseline | Image-content/coordinate ablations and transparent reporting of negative results |
| Exact duplicates only are audited | Additional near-duplicate and scene-level review |
| Local-only research software | Institutional access controls, protected storage and operational review before multi-user deployment |

Before recruiting students, obtain the institution's applicable ethics/IRB
review and explain the study purpose, camera/model processing, foreseeable
risks, retention, withdrawal and contacts. Participation must be voluntary and
free of grade/teacher pressure. Obtain required guardian permission and student
assent where applicable. A software checkbox or protocol reference is not ethics
approval.

Use pseudonymous IDs, separate any identity key, restrict/encrypt stored records
and define deletion procedures. Gitignore reduces accidental commits; it is not
access control. Neither the Streamlit dashboard nor the webcam collector is a
hosted authenticated institutional data portal.

The next scientific step is a counterbalanced, appropriately powered study on
real educational diagrams, with independently validated gaze and comprehension
measurements. Report exclusions, missingness, error, participant-level variation
and negative findings alongside averages. Detailed status is maintained in
[project_status.md](docs/project_status.md).

## 13. Architecture and repository layout

Scientific calculations live in reusable Python modules; the dashboard selects
inputs and presents their outputs.

```text
Recorded COCO JSON + photographs → datasets/ → visualization/ + analysis/
Actual diagram events + scores  → education/ → comparisons + study reports
Consented browser estimates     → collection/ → raw alignment + quality checks
Real disjoint COCO derivatives  → ml/ → training, held-out metrics, predictions
                                           ↑
                             dashboard/ presents separate workspaces
```

```text
EduGaze/
├── streamlit_app.py                 # Dashboard entry point
├── src/edugaze/
│   ├── datasets/                   # COCO parsing, image matching, alignment
│   ├── visualization/              # Origin-labeled scanpaths and densities
│   ├── analysis/                   # Statistics, rectangular AOIs and reports
│   ├── education/                  # Independent diagram-study schema/workflow
│   ├── collection/                 # Experimental browser collector/raw import
│   ├── ml/                         # Data splits, CNN, metrics and inference
│   └── dashboard/                  # Streamlit views and adapters
├── configs/                        # AOIs, educational templates, ML config
├── data/
│   ├── raw/                        # Unmodified local COCO inputs
│   ├── processed/                  # Reproducible local derivatives
│   ├── synthetic/                  # Small artificial software fixtures
│   └── educational/                # Separate raw/processed/synthetic studies
├── Dataset/                        # Preserved original supplied ZIPs
├── third_party/                    # Unchanged local extracted references
├── outputs/                        # Local reports, checkpoints and figures
├── docs/images/                    # Repository-relative README images/hashes
├── tests/                          # Unit, integration and Streamlit AppTest
├── tools/                          # Acquisition, reporting and browser scripts
├── docs/                           # Methods, architecture, licenses and status
└── legacy/house_price_eda/          # Preserved unrelated original work
```

Raw data, private study files, local outputs and new environment files are
ignored. The repository historically tracks some Windows virtual-environment
files; this work does not delete them. Model checkpoints and source datasets
are not automatically bundled with a fresh clone. Existing valuable work and
archives remain preserved.

## 14. Documentation, references and licenses

| Guide | Read it for |
| --- | --- |
| [System architecture](docs/system_architecture.md) | Module boundaries, data routes and provenance |
| [COCO-FreeView integration](docs/coco_freeview.md) | Exact acquisition links, publisher schema and geometry |
| [Recorded-gaze visualization](docs/human_gaze_visualization.md) | Scanpath order, weighting, smoothing and publication output |
| [Gaze statistics and AOIs](docs/gaze_statistics_aoi.md) | Statistical definitions, missingness, boundaries and transitions |
| [Educational studies](docs/educational_studies.md) | CSV schemas, annotations, comparisons and replacing synthetic data |
| [Webcam collection](docs/webcam_collection.md) | Calibration, raw estimates, privacy and accuracy limitations |
| [ML baseline](docs/ml_baseline.md) | Reference review, leakage controls, architecture, metrics and reproduction |
| [Datasets and licensing](docs/datasets_and_licensing.md) | Source rights and software/data reuse boundaries |
| [Feature status](docs/project_status.md) | Implemented software versus unverified research claims |

The supplied **Scanpath_Prediction** reference was inspected, including its
source, dependencies, research assumptions and top-level MIT license. Its
GAIL/PPO search policy expects goal-directed COCO-Search18 labels and semantic
belief maps. Those assumptions differ from free-viewing saliency, so its code
and pretrained checkpoints were not reused. The new baseline uses newly written
code and existing validated EduGaze loaders. The reference's embedded MultiMatch
component needs a separate upstream license review before extraction.

The **GazeTrack-Education-Starter** archive has no explicit code-license grant in
the supplied material; its code/assets were not copied. The separate experimental
**WebGazer** component retains GPL-3.0-or-later notices, full license and pinned
source provenance. Its license must not be confused with the Scanpath code's MIT
license or with dataset permissions. No project-wide license or permission to
redistribute source research data has been invented.

Cite the original research when using its data or discussing its methods:

- Chen et al. (2022), *Characterizing Target-Absent Human Attention*.
- Yang et al. (2023), *Predicting Human Attention using Computational Attention*.
- Yang et al. (CVPR 2020), *Predicting Goal-directed Human Attention Using Inverse
  Reinforcement Learning* — the inspected reference implementation.

Publisher links, licensing evidence and detailed source inventories are collected
in the linked method documents. README assets include owned synthetic stimuli,
explicitly schematic diagrams, aggregate statistics and measured metric charts;
none claim real educational participant outcomes.
