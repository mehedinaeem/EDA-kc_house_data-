# Experimental webcam gaze collection — Phase 7

This is a working local prototype, **not a validated research eye tracker**. No
real volunteer data or accuracy measurements have been created. COCO-FreeView
is not used by this collector. Its predictions are different from the recorded
COCO fixations and from the clearly labeled Phase 6 artificial demonstration.

## Feasibility and dependency review (2026-11-16)

[Brown HCI WebGazer](https://github.com/brownhci/WebGazer) supplies browser-based
screen-coordinate gaze regression using camera-derived eye features and screen
calibration. It fits this prototype and has an upstream source tree with 2026
copyright. This does not guarantee future maintenance or scientific reliability.
The exact unmodified bundle is pinned to commit
`b12701dd7b6d7b00d4b8dbebf87fdec840c24999`, with SHA256 and GPL-3.0-or-later notices in
`src/edugaze/collection/web/vendor/PROVENANCE.md`. The full license is preserved.
Do not assume it is MIT-licensed or distribute a combined derivative under
incompatible terms; review corresponding-source and other GPL obligations.

[jsPsych's maintained WebGazer integration](https://www.jspsych.org/latest/overview/eye-tracking/)
provides experiment orchestration and separate calibration/validation; it uses
the same estimator rather than offering an independent accuracy improvement.
Its [validation plugin](https://www.jspsych.org/latest/plugins/webgazer-validate/)
measures target errors and tolerance coverage. EduGaze implements a smaller
separate flow without adding another JavaScript experiment framework.
[MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
outputs face landmarks, blendshapes and transforms, not calibrated screen gaze.
It is not a drop-in replacement for screen-coordinate estimation. A new
landmark-to-screen model would require independent calibration and validation.
WebGazer itself loads upstream model assets; the prototype is not fully offline.

## Run locally on Ubuntu

From the existing repository:

```bash
source .venv/bin/activate
python -m edugaze.collection.server
```

Open **http://localhost:8520** in desktop Chrome/Chromium. Use localhost rather
than a LAN URL: browser camera access needs a secure context. The server binds
127.0.0.1 and offers static files only; there is no POST/upload/save endpoint.
Stop it with Ctrl+C. The Streamlit sidebar includes **Experimental webcam
collection**, with a link and launch command. No new Python runtime dependencies
are required. Browser models may need network access on first camera start.
Camera-denial, model-load and compatibility failures are displayed; reload to retry.

1. Researcher provides approved participant information and protocol reference.
2. Volunteer explicitly consents; only then is WebGazer loaded and camera access
   requested. There is no video recording API, video upload or video export.
3. Upload a PNG/JPG (20 MB / 20 million pixel limits), specify diagram ID/version.
   Use the exact uploaded file later for hash-verified alignment. Avoid JPEG EXIF
   rotations; Phase 6's importer rejects them rather than silently misaligning.
4. Calibrate at nine viewport positions, five clicks per target while looking at
   it. Automatic mouse training is disabled after initialization.
5. Validate at five held-out locations, two seconds each. The first 500 ms at
   each target are excluded; remaining predictions do not train the model.
6. Validation passes only if each target has at least ten valid predictions,
   at least 70% within a radius of 10% of the smaller viewport dimension, and
   at least 80% of observed callbacks contain valid predictions. Median and
   p90 Euclidean errors are reported in CSS pixels. These are **prototype coarse
   gates**, not literature-established guarantees. No angular accuracy is inferred.
   Missing callbacks cannot be counted as missing observations; target counts and
   exported timestamps expose rate/gaps separately.
7. Start the diagram task. Stop voluntarily, then optionally answer the researcher
   question. Answers are exported as text and **never automatically scored**.
   Camera tracks stop when the task stops. One task per session; reload for a
   new anonymous session. Random IDs are not student names or account identifiers.
8. Export session JSON and raw-sample CSV. JSON is the authoritative package:
   calibration evidence, consent version/time/reference, IDs, image SHA256,
   natural dimensions, actual rendered rectangle, viewport and devicePixelRatio,
   task times, events, raw predictions and unscored response. CSV is a convenient
   sample table and requires its JSON for registration/provenance.
9. Withdrawal stops camera tracks and erases application-held samples. It cannot
   erase files already downloaded; explain the researcher's deletion procedure.

Resize, scroll, hidden-tab or lost focus stops a current task and invalidates
calibration. Recalibrate and reassess before a new task. Head movement, camera
movement and lighting changes may also invalidate accuracy without a browser
resize event; researcher supervision and independent post-task validation are
still needed. The current prototype has no automatic drift correction or
post-task validation and must not be used for unsupervised definitive studies.

## Raw data and analysis integration

Raw samples have `sample_index`, monotonic `t_ms` from `performance.now()`,
`task_elapsed_ms`, `x_css`, `y_css`, `valid_prediction`. Null predictions remain
null; no confidence score is fabricated. Callback time is the time received by
JavaScript, not camera exposure or hardware eye-tracker time. UTC strings mark
consent/task boundaries; they are not per-frame synchronized exposure timestamps.
Kalman smoothing is explicitly disabled. Viewport coordinates are CSS pixels,
not physical display pixels; do not multiply them by devicePixelRatio when using
the measured CSS rectangle.

`edugaze.collection.importer.load_raw_session` validates schema, task sequence,
consent evidence and exact image hash/dimensions; it uses the existing generic
coordinate alignment utility to map `(x-left)*natural_width/rendered_width` and
the corresponding y expression. Outside/missing predictions are retained and
flagged. It reports rate, maximum gap, initial/final unobserved intervals and
valid-coordinate fraction. Calibration pass evidence is reported, not blindly
converted into a statement of accurate gaze.

After collecting a real approved session, keep it in ignored private storage:

```bash
python tools/analyze_webcam_session.py \
  data/educational/webcam/webcam_raw_session.json \
  /path/to/the/exact/uploaded_diagram.png \
  --out outputs/private_webcam_analysis
```

This creates aligned raw CSV, sampling-quality JSON and a 300-DPI raw-sample
occupancy PNG using NumPy/OpenCV/Matplotlib. Occupancy is count-weighted samples,
not dwell time, fixation count, or equal-participant-weighted attention. Uneven
callback rates bias occupancy. Never compare its color intensity to Phase 3
fixation maps as if the measurement units matched.

**Fixation detection is intentionally not implemented.** Raw exports lack
`fixation_index`, have their own schema and are rejected by the Phase 6 fixation
CSV loader. Do not rename samples to fixations, manufacture durations, or join
unscored answers to comprehension scores. A future derived-fixation adapter must
retain raw provenance and document a validated detector (e.g. dispersion or
velocity thresholds in stated units), minimum rate/coverage, maximum gaps,
blink handling, minimum duration, threshold sensitivity and derived labels.
Webcam data with inadequate temporal sampling must not be fed into such a detector.
Only then should derived events enter fixation/AOI statistics.

## Scientific and participant safeguards

Measured validation errors can span multiple small regions. Large AOIs still
need independent validation, error-aware sensitivity analysis and predeclared
exclusion criteria; the coarse pass gate does not justify small-region claims.
Do not equate prolonged looking with learning or difficulty. Report exclusions,
model/version, rate distribution, hardware, light/head constraints, calibration
and validation outcomes, and distinguish estimates from observed eye-tracker
fixations. Comprehension requires independently scored assessments.

Obtain an institutional ethics/IRB decision **before** enrolling students. Apply
local law and institutional policy; approval/reference text in this UI is not
proof of approval. Provide purpose, camera/model processing, foreseeable privacy
risks, researcher/ethics contacts, retention and deletion policy, voluntary
withdrawal, and alternatives without grade/teacher coercion. Where required,
obtain guardian permission and age-appropriate assent. [HHS OHRP children research
guidance](https://www.hhs.gov/ohrp/regulations-and-policy/guidance/faq/children-research/index.html)
is relevant for applicable US-regulated research; it is not a substitute for
Bangladesh or other local institutional review.

No microphone is requested by this application. WebGazer uses local camera
processing; model requests may reveal IP/request metadata externally. Review
upstream/model network behavior before promising fully offline privacy. Model
persistence is disabled with `saveDataAcrossSessions(false)` and regression data
is cleared. Consent references, question text and exports should contain no
names, emails or student IDs. Use a separate protected reidentification key only
if required by an approved protocol. Encrypt files, restrict access and define
retention/deletion. Gitignore protects against accidental commits, not disclosure.
Browser memory, downloads and screenshots are still sensitive storage.

## Verification and remaining limitations

```bash
MPLCONFIGDIR=/tmp/edugaze-matplotlib python -m unittest discover -s tests -v
python tools/test_collection_browser.py
```

Unit tests cover hash/consent checks, timestamps, missing/outside predictions,
coordinate registration, sample occupancy and rejection by fixation APIs. The
Chrome protocol test uses an explicitly fake estimator: it exercises consent,
45 calibration clicks, held-out validation with no training leakage, task start/
stop, optional response, downloads, Python import and withdrawal. Its outputs
are labeled **FAKE_ESTIMATOR_PROTOCOL_TEST_NOT_ACCURACY** and contain no purported
real student session. This verifies software flow only. Real camera compatibility,
face detection/model downloads, estimation latency, accuracy, drift and scientific
sampling adequacy must still be tested manually with consenting volunteers and
approved procedures. No actual webcam or participant accuracy has been verified
by automated tests.
