# EduGaze system architecture

EduGaze is a local Python research workspace with a separate browser estimator.
Scientific logic lives in reusable modules; the UI controls selection and export.

```mermaid
flowchart TD
  C[Official COCO-FreeView photographs and recorded fixations] --> L[Validated COCO loader and image matching]
  S[Student diagram, recorded fixation CSV and optional actual scores] --> E[Educational study validation and hash-bound registration]
  L --> V[Recorded gaze scanpaths and heatmaps]
  E --> V
  L --> A[Gaze statistics and rectangular AOI analysis]
  E --> A
  A --> R[Tables, charts, CSV and JSON reports]
  E --> COMP[Participant and original/redesigned comparisons]
  C --> P[Image and participant disjoint ML preparation]
  P --> T[PyTorch training on train split; validation selects checkpoint]
  T --> M[Explicitly labeled model prediction inference]
  P --> H[Held-out internal test targets]
  M --> EV[CC, NSS, SIM and KL evaluation]
  H --> EV
  B[Consented browser webcam calibration and validation] --> RAW[Raw estimated gaze JSON/CSV]
  RAW --> Q[Registration, sampling diagnostics and sample occupancy]
  RAW -. no validated fixation detector .-> X[Not admitted to fixation statistics]
  UI[Streamlit research dashboard] --> V
  UI --> A
  UI --> COMP
  UI --> M
  UI --> B
```

## Module boundaries

| Package | Responsibility |
| --- | --- |
| `datasets/coco_freeview.py` | Actual publisher schema, trial/participant IDs, matching stimuli, validity flags, CSV export |
| `datasets/alignment.py` | Explicit canvas/content rectangle → image coordinates; no inferred padding or clipping |
| `visualization/` | Recorded fixation order/durations and Gaussian attention densities with origin labels |
| `analysis/` | Fixation/participant/trial statistics, timing coverage, AOI membership/transitions, reports |
| `education/` | Independent diagram study schema, hash-bound AOIs, paired comparisons, actual-score joins, synthetic demo |
| `collection/` | Loopback static server, isolated consented browser estimator, raw-sample importer/quality checks |
| `ml/` | Disjoint data preparation, small CNN, train/checkpoint/inference, saliency metrics and evaluation |
| `dashboard/` | Streamlit navigation and adapters; no copied statistical or ML algorithms |
| `tools/` | Acquisition, verification, report generation and optional Chrome workflow tests |
| `tests/` | Unit/integration/AppTest checks; explicit artificial fixtures and conditional local real-data checks |

## Provenance and unit boundaries

Recorded COCO fixation coordinates, recorded student fixation events, artificial
study events, webcam raw model estimates and CNN model predictions are distinct
measurement kinds. A rendered heatmap is not proof that underlying events were
recorded; origin labels and metadata persist in PNG/report exports. Raw webcam
samples do not have fixation indices or durations and are rejected by the student
fixation importer. ML predictions have no participant observations or chronology
and never feed fixation/AOI counts. Density values and their count/duration/sample
weighting are declared explicitly.

Data uses top-left x/y coordinates, explicit image dimensions and registration.
Timing fields remain unknown unless actually observed. Complete durations and
observed subtotals are separate; no fabricated TTFF from summed durations. AOIs
use half-open bounds, reject overlap and bind to the diagram's file hash.

## Storage and execution

Raw COCO files live under `data/raw/coco_freeview/`; raw student files under
`data/educational/raw/`; webcam exports under ignored private
`data/educational/webcam/`. Prepared ML derivatives live under `data/processed/`.
The artificial educational demo is separately labeled under
`data/educational/synthetic/`. Reports/checkpoints are local ignored `outputs/`.
Reference ZIPs and their unmodified extracts stay under `Dataset/` and
`third_party/`; unrelated original work remains in `legacy/house_price_eda/`.

Streamlit binds loopback (8501 by default); the static webcam collector binds
127.0.0.1:8520 and exposes no upload/storage API. Camera inference and session
memory reside in the browser; model assets may require external downloads.
Only user-triggered downloads persist collector results. No raw camera video is
stored. Neither interface is a deployed, authenticated institutional data portal.

The Python baseline runs as `python -m edugaze.ml.experiment`. Optional torch is
imported only on ML paths; core analyses work without it. CPU deterministic
algorithms, configs, source/artifact hashes and explicit stage commands support
reproduction. Test targets are read only by the separately invoked evaluator;
training selects a checkpoint using validation alone. Dashboard checkpoints are
trusted local state dictionaries loaded with `weights_only=True`.

## Testing boundaries

Unit tests check parser errors, alignment, missing values, trial gaps, timing,
AOI edges, exports, saliency formulas, grouping/leakage, deterministic training,
checkpoint inference and labels. Streamlit AppTest covers UI workflows.
Optional Chrome scripts verify actual interactions/downloads, including the
new trained-model inference page. Fake-estimator webcam tests establish software
flow, not real eye-tracking accuracy. Synthetic comprehension tests establish
schema/joins, not student outcomes. Test reports must retain these distinctions.
