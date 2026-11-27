# Feature status, evidence and research limitations

Phase 8 implementation builds on the existing repository and preserves prior
uncommitted work. Nothing is pushed, deployed or enrolled automatically.

## Completed software capabilities

| Area | Implemented capability | Evidence boundary |
| --- | --- | --- |
| Repository foundation | Modular Python package, environment, raw/processed/synthetic separation, preserved legacy/reference material | Code organization is not validation of a research hypothesis |
| Real dataset integration | Verified COCO-FreeView JSON/image matching, coordinate checks, normalized CSV, provenance | Released train/validation data only; official test labels unavailable |
| Recorded gaze visualization | Chronological scanpaths, optional durations, individual/pooled heatmaps, PNG exports | Recorded natural-photo gaze only; no inferred timing |
| Gaze/AOI analysis | Statistics, non-overlapping rectangular AOIs, participant views, transitions, CSV/JSON/charts | Unknown timing stays unknown; pixel distances are not eye rotation/velocity |
| Dashboard | Local Streamlit explorer, selections, visualizations, analysis and exports | Local research interface, not an authenticated hosted portal |
| Educational studies | Diagram upload, interactive AOIs, separate student fixation schema, versions, paired comparisons and optional actual-score joins | Main example is synthetic; no real student dataset supplied |
| Experimental collection | Consented local browser estimator, calibration/held-out checks, task/raw data exports and raw alignment diagnostics | Partial prototype; real camera accuracy/drift not verified |
| ML baseline | Real-data preparation, disjoint image/participant groups, count-based targets, PyTorch CNN, CPU training, checkpoints, held-out metrics, dashboard inference | Small single-seed natural-photo pilot; not official benchmark or educational validation |
| Documentation | Setup/commands, architecture, source/license review, schemas, ethics, limitations and reproducible experiment config | Compliance depends on institutional decisions and actual procedures |

## Measured verification

- **98 automated unit/integration/Streamlit AppTest tests passed** with installed
  optional PyTorch and real local COCO data; no skipped tests in that run.
  Eight new tests cover ML split/duplicate/participant leakage, coordinate target
  construction, analytical metrics and undefined values, checkpoint training,
  deterministic repetition, held-out evaluation, prediction labels/dimensions
  and prepared-file tampering. Unit fixtures are explicitly artificial.
- `python -m pip check` found no broken requirements.
- Actual real-data pilot: train/validation/test = 512/96/96 images with 6/2/2
  disjoint participants. Targets contain 46214/2976/3221 recorded fixations.
  Six CPU epochs, best epoch 6, 9361 model parameters. See full
  [methods and measured results](ml_baseline.md).
- Repeated fixed-configuration real-data training produced bit-identical CPU
  model weights; serialized checkpoint hashes differ because run metadata can
  differ. Reproducibility evidence is saved with the run.
- Actual trained-checkpoint Chrome dashboard test verified inference, 1050×1680
  probability-map alignment, PNG/NPY/JSON downloads, missing-checkpoint handling
  and stale-output removal, with no page errors.
- Recorded-gaze Chrome regression verified image/participant selection, scanpath
  stepping, heatmap generation, AOI analysis and CSV/JSON/PNG/ZIP downloads.
- Educational Chrome regression verifies interactive AOI annotation, synthetic
  student plots/comparisons and export, without claiming real student evidence.
- Webcam Chrome protocol testing uses an explicitly fake estimator. Real bundle
  loading and camera-denial handling were checked separately in Phase 7; this
  does not establish successful real-camera gaze estimation.

Local verification artifacts are under `outputs/phase8_prediction_browser/`,
`outputs/phase8_recorded_gaze_browser/`, `outputs/phase8_educational_browser_final/`,
`outputs/webcam_protocol_test/`, `outputs/ml_cpu_pilot/`,
`outputs/ml_cpu_pilot_test/` and `outputs/phase8_verification/`.
Generated outputs are ignored and may be absent in a fresh clone; follow the
README commands to reproduce them rather than assume bundled results exist.

## Incomplete or scientifically unverified

1. No approved real educational participant study has been conducted here. No
   claim of improved comprehension, design quality or educational effectiveness
   follows from software completion, synthetic scores or natural-photo saliency.
2. Webcam collection has no measured real-device accuracy, validated post-task
   drift assessment, validated fixation detector or automatic fixation/AOI
   statistics. Raw samples cannot be relabeled as fixations. Small AOIs may be
   smaller than spatial error; even large AOIs need validation.
3. The baseline is not a reproduction of the reference RL model. No DCB/Detectron2
   training, search policy, scanpath prediction or pretrained reference checkpoint
   is used. No GPU run was available. The CNN does not win every metric against
   the training-only prior; image-content understanding is not demonstrated.
4. ML evaluation uses one seed, limited images, low-resolution maps and only two
   evaluation participants per split. It has no multi-seed uncertainty/significance
   estimate or official withheld-test score. Exact-pixel duplicates are audited;
   semantic/near-duplicate scenes still need an independent review.
5. The dashboard and collector are local tools, without production authentication,
   access control, encrypted institutional storage or multi-user study management.
   Gitignore is not a privacy mechanism. Source/data/model licenses and consent
   obligations still apply to any sharing.
6. Dependency snapshots describe the observed environment, not universal
   compatibility. CUDA determinism and different-version reproducibility are
   not inferred from CPU checks. Browser model assets may need network access.

## Future research

Obtain ethics review and recruit volunteers without academic coercion; calibrate
and independently validate eye-tracker accuracy on educational stimuli. Collect
counterbalanced original/redesigned tasks with matched assessment instruments,
real comprehension scores and preregistered hypotheses/exclusions. Plan sample
size and distinguish within-participant from between-participant effects.

Evaluate webcam error/drift/rate under realistic lighting/head motion; only then
validate an explicitly documented fixation detector with sampling-quality gates.
Use uncertainty-aware AOI definitions and compare against a suitable reference
tracker. Do not infer understanding from dwell time alone.

Expand ML evaluation with near-duplicate auditing, full candidate pools, multiple
seeds and participant folds, independent test data, controlled center-prior and
image-content ablations, and scientifically justified architectures/metrics.
Educational transfer requires actual educational gaze training/evaluation data,
not relabeled COCO observations or synthetic demonstrations. Report negative
results and per-image/participant uncertainty as well as averages.
