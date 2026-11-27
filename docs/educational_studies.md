# Educational diagram study workflow — Phase 6

This is a **separate educational study**, not a reinterpretation of COCO-FreeView.
COCO-FreeView contains natural-photograph gaze. It provides no student observations
on the diagrams uploaded here and no educational comprehension outcomes. The new
adapter never imports or samples its fixations. The natural-image dashboard remains
available separately.

The existing registration, scanpath, density, gaze-statistics and rectangular-AOI
functions are reused. There is no machine learning or automatic comprehension score.

## Start the educational workspace

```bash
cd /home/mehedinaeem/Desktop/Code/EduGaze
source .venv/bin/activate
python -m streamlit run streamlit_app.py
```

Choose **Educational study**, or open
**http://127.0.0.1:8501/?workspace=education** directly. This route works even if the
COCO dataset is missing. The normal localhost server must be running in your terminal.

### Two explicit provenance modes

- **Synthetic demonstration**: generated CNN original/redesigned schematics, artificial
  gaze, durations, timestamps and scores. Every input row carries
  `data_origin=synthetic_demo`. The UI has a persistent synthetic banner; PNG titles,
  PNG metadata, CSV tables and JSON reports also carry the synthetic identity. No
  results from this mode are evidence about students or learning.
- **Recorded student study**: your own consented, pseudonymous measurements for the
  exact uploaded educational stimulus. Every input row must declare
  `data_origin=recorded_student`. Mixed origins, COCO schemas, missing identities and
  stimulus-checksum mismatches are rejected. Changing a demo label does **not** turn
  artificial records into measured student data.

No real student dataset was supplied or collected in this phase. The main example and
browser test use the fully labeled artificial study; measured-mode contract tests use
artificial test fixtures in memory, not purported actual student observations.

## Workflow

1. In recorded mode, choose a safe **Study ID** and **Diagram family ID**. Upload an
   original PNG/JPG and, optionally, a redesigned version of the same instructional
   content. CNNs, computer networks, neural architectures, flowcharts and biology
   illustrations are all supported; no image-content classifier is assumed.
2. Preview the selected version. On **Diagram & AOIs**, drag a rectangle directly
   on the image. Give it a unique ID/name and click **Add selected region**. The
   editor supports exact pixel adjustments, added rows and deletion via **Apply AOI
   table**. Rectangles use image coordinates and must be nonoverlapping and in bounds.
3. **Save AOIs as JSON/CSV** to your local machine. Saved annotations bind the Study
   ID, diagram family/version, image checksum, dimensions and provenance. Reimporting
   a saved annotation document for another stimulus/version is rejected. Keep logical
   AOI IDs consistent across designs only when they denote the same instructional
   component; position alone does not establish semantic correspondence.
4. Download the **Stimulus manifest**, gaze template and optional comprehension
   template. Record and export actual fixation events from your eye-tracking study
   using the format below. No gaze positions are inferred from the diagram.
5. Upload the student fixation CSV and, optionally, measured comprehension results.
   Review coordinate-valid and rejected/padding-event counts before interpretation.
6. On **Student visualizations**, select a participant/trial and generate a scanpath;
   choose the selected student or all students for a duration/count heatmap. Sigma,
   opacity and PNG DPI are configurable. The original order, gaps and durations are
   handled by the existing validated modules.
7. On **Comparisons & scores**, compare participant/trial statistics, region metrics,
   original/redesigned summaries, matched participant deltas and available measured
   comprehension scores. Missing scores are not filled or predicted.
8. On **Study exports**, prepare JSON/CSV tables, annotated charts, diagrams, aligned
   gaze and a ZIP. Choose report PNG DPI separately; including every participant's
   PNGs is optional because large studies create larger bundles. Current selected
   scanpath/heatmap PNGs are included if generated. Annotation/source/settings changes
   invalidate prior results instead of silently exporting stale artifacts.

Uploads and analyses are kept in the local server/session, using temporary files when
needed by the existing writers. Annotation persistence and report saving are explicit
browser downloads. Save those files to institution-approved storage. Restarting the app
clears in-memory state; this is not a secure-erasure guarantee for downloaded files,
OS temporary storage, backups or a crashed process.

## Separate educational fixation CSV

A header-only template is at `configs/educational/student_gaze_template.csv` and is
also downloadable from the app. **This is fixation-event data, not raw gaze samples.**
Use a documented eye-tracker/fixation-detection procedure before import. Preserve
calibration/validation reports, exclusion criteria and processing versions separately.

| Field | Required meaning |
| --- | --- |
| `study_id` | One study ID matching the workspace |
| `diagram_id` | Diagram family ID, shared by its original/redesigned versions |
| `version` | `original` or `redesigned` |
| `participant_id` | Pseudonymous ID; never a name/email/student number |
| `trial_id` | Original trial identifier, unique within that participant/diagram/version |
| `data_origin` | `recorded_student` for measured student events; `synthetic_demo` only for artificial tests |
| `diagram_sha256` | SHA-256 of the exact presented image file; copy from the stimulus manifest |
| `fixation_index` | Original zero-based within-trial order; duplicates rejected; gaps retained |
| `x`, `y` | Measured coordinates in the explicitly declared coordinate system |
| `coordinate_space` | `image_pixels` or `display_pixels`; no unit guessing |
| `canvas_width`, `canvas_height` | Positive integer dimensions of that coordinate canvas |
| `content_x`, `content_y` | Actual upper-left of the rendered diagram on the canvas |
| `content_width`, `content_height` | Actual rendered diagram size on that canvas |
| `duration_ms` | Optional measured duration in milliseconds; leave unknown values blank |
| `fixation_onset_ms` | Optional observed onset in milliseconds on the trial clock |
| `trial_start_ms` | Optional observed stimulus/trial start on that same clock |

IDs are 1–64 letters, digits, underscores, hyphens or periods, beginning with a letter
or digit; traversal-like IDs are rejected. CSV identifiers remain strings, preserving
leading zeros. A study import cannot silently combine another study, an unuploaded
version, an unbound image or synthetic and measured records. Extra acquisition columns
are retained but are not automatically interpreted as validity/calibration decisions.

The canonical adapter adds image-space coordinates, dimensions, bounds/duration flags
and an internal `record_index` so the established analysis functions can run. This key
is derived grouping metadata, not an observed trial number; the original trial_id is
always retained. Source CSV SHA-256 fingerprints are included in reports.

### Alignment rules

For `image_pixels`, canvas size must equal the decoded image size and the content
rectangle must be `(0, 0, image_width, image_height)`. Coordinates remain identical.

For `display_pixels`, supply the **measured rendering rectangle**, including actual
translation/padding. The shared registration utility maps:

```text
x_image = (x - content_x) * image_width  / content_width
y_image = (y - content_y) * image_height / content_height
```

Aspect-preserving centering, stretching, cropping and browser/device-pixel conversions
are never guessed from the file dimensions. Use one documented pixel convention
throughout acquisition; convert CSS/device units explicitly before import. Registration
must be constant inside a trial, although separate trials can have different canvases.

Negative/out-of-canvas positions, padding hits and missing coordinates remain present
and flagged; they are not clipped or replaced. Invalid/missing durations remain unknown.
Count heatmaps can use a valid position with an unknown duration; duration heatmaps
cannot. TTFF requires complete valid coordinates and genuinely observed onset/origin
times, using the Phase 4 validity rules. The synthetic demo's timings are simulated
and are explicitly identified as such; they must never be copied into a measured study.

Images are bounded to 20 MB / 20 million pixels. PNG transparency is composited on
white, which must match the actual presentation background. Non-default JPEG EXIF
orientation is rejected instead of silently rotating the stimulus; normalize files
**before** presenting/collecting gaze, then retain those exact bytes. Dimensions,
checksums and transform checks validate metadata consistency, not eye-tracker accuracy.
Use calibration/validation targets and inspect overlays against known positions.

## Optional comprehension CSV

The template `configs/educational/comprehension_template.csv` has:

```text
study_id,diagram_id,version,participant_id,trial_id,data_origin,diagram_sha256,assessment_id,score,max_score
```

Scores must be finite and satisfy `0 <= score <= max_score`, with positive max_score.
No default score or maximum is invented. A score is joined only to the exact observed
gaze trial and stimulus; duplicates and unmatched trials raise errors rather than
silently duplicating/dropping outcomes. Keep the full original assessment file if your
class includes people outside the eye-tracked subset; prepare a documented matching
subset for this workflow instead of destroying unmatched outcomes.

One assessment result per trial is supported in this schema. `assessment_id` identifies
an actual common or explicitly equivalent instrument/scoring rule, not just the word
“quiz”; it must have one scoring scale per study/diagram. Different instruments are
not combined into a version-paired score comparison merely because both can be
expressed as percentages. Additional assessments/pre-post designs require a prespecified
outcome table or a later schema extension, not ambiguous duplicate trial rows.

`score_percent` is calculated only from observed score/max_score. Joined tables retain
gaze trials lacking a score. Scatter plots use complete measurement pairs. Missing
outcomes are never estimated from gaze duration, position or design version.

## What comparisons mean

- Gaze statistics and AOI metrics use the existing Phase 4 definitions and missing-value
  rules. Region-level trial and participant tables compare logical AOI IDs, not guessed
  semantic matches.
- Multiple trials are averaged within each participant/version first; version summaries
  give those participants equal weight. Available-trial/participant counts accompany
  each metric. This is not an inferential repeated-measures model.
- Original/redesigned deltas include only participants observed in both versions.
  Unmatched participants remain visible in the separate version tables. Pixel-path
  deltas are null if the two versions use different-sized image canvases.
- Comprehension associations are descriptive Pearson correlations within the same
  study, diagram, version and assessment. Repeated observations are first aggregated
  by participant. Fewer than three independent complete participants or constant data
  yield null, not a fabricated zero correlation. No p-values or significance claims
  are generated.
- **Longer fixation does not automatically indicate understanding, engagement,
  confusion or difficulty.** A changed attention pattern does not establish improved
  learning. Scores also need a valid instrument and study design before educational
  conclusions are justified. No recommendation to grade individual students is made.

For an original/redesigned study, keep instructional content comparable, specify tasks
and outcomes in advance, record prior knowledge and calibration quality, and randomize
or counterbalance version order where suitable. Address practice/memory effects,
exposure time, task difficulty, diagram/AOI size, participant differences and missingness.
Matched tables are descriptive; they do not make these confounders disappear.

## Consent, privacy and ethics before real collection

Have your institutional ethics/research-review body determine required approvals and
local legal/sponsor requirements **before** recruitment or recording. This app neither
obtains consent nor certifies an ethical approval. Rules depend on jurisdiction,
institution, funding, participant age and protocol. HHS OHRP provides primary guidance
on [informed consent](https://www.hhs.gov/ohrp/regulations-and-policy/guidance/faq/informed-consent/index.html)
and [research involving children](https://www.hhs.gov/ohrp/regulations-and-policy/guidance/faq/children-research/index.html).
Those US resources illustrate review/consent protections; they do not determine what
approval is required for a study in another country or institution.

Prepare an approved participant information sheet covering the purpose, diagram tasks,
what gaze and assessment data are collected, expected duration, foreseeable discomfort,
confidentiality limitations, access/sharing, retention, withdrawal process and study
contacts. Participation should be voluntary, with no grade/teacher-pressure penalty for
declining. Provide a non-research alternative. For minors or people unable to give
independent consent, obtain the permission/assent arrangements required by the relevant
review body and jurisdiction; do not assume adult consent procedures suffice.

Use study codes rather than names, emails, student numbers or identifiable classroom
records. Keep any identity key and consent documents separately in restricted storage.
Collect only necessary data; webcam/face/video recordings require their own justified,
consented protocol rather than being silently included. Pseudonymized gaze is not
necessarily anonymous, especially when linked to other records.

Define access roles, encrypted approved storage, a retention/deletion schedule and an
incident process. Explain withdrawal limits after anonymization/aggregation rather than
promising deletion that cannot be performed. Protect exports, browser downloads,
backups and temporary storage. Git-ignore is not encryption or access control. The
local loopback server is not a publicly deployed/authenticated research portal.

## Replace the demo with measured records

1. Complete the applicable review/consent and acquisition protocol.
2. Use **Recorded student study** and new study/pseudonym IDs.
3. Upload the actual instructional stimulus files and save the manifest/AOIs.
4. Present those exact files, measure the rendering rectangle and eye-tracker quality,
   and export actual fixation events using the header-only educational template.
5. Leave unavailable duration or timing fields blank; do not reuse demo rows/timestamps.
6. Supply measured, correctly keyed comprehension results only if collected.
7. Inspect alignment and quality tables, then save the study report to approved storage.

Measured inputs belong under `data/educational/raw/` if saved in this repository;
derivatives belong under `data/educational/processed/`. Both are ignored except for
README guidance. The explicit artificial example stays under
`data/educational/synthetic/cnn_demo/`. COCO data remains separate under
`data/raw/coco_freeview/` and never becomes a student dataset.

## Demo files, commands and verification

```bash
# The example is already present. For a new independent artificial example folder:
python tools/make_educational_demo.py --out data/educational/synthetic/my_new_demo
# Analyze the bundled on-disk synthetic study into a fresh result directory:
python tools/analyze_educational_demo.py --out outputs/my_new_synthetic_study --dpi 300
python -m unittest discover -s tests -v
# Optional Chrome test, with its own server on port 8510:
python tools/test_educational_browser.py --start-server --out outputs/my_new_education_browser_check
```

The bundled example contains four artificial participant IDs, original/redesigned CNN
schematics, four annotated regions per version, 64 artificial fixation events and eight
artificial scores. Values are seeded software fixtures, not designed evidence of an
improvement. Its diagrams are generated programmatically; no natural-photo gaze or
external educational dataset is reused.

Example reports are in `outputs/educational_synthetic_analysis/`; browser screenshots,
saved interactive annotations and a downloaded ZIP are in
`outputs/educational_browser_verified/`. New tests cover checksum/provenance separation,
registration/padding, missing timing, JPEG orientation/PNG transparency, version/score
joins, participant aggregation, synthetic labels, annotations and dashboard ingestion.
The browser test draws a real rectangle using pointer events, saves its annotation,
generates synthetic student visualizations, compares versions/scores and downloads the
complete report. No real-student learning claim follows from any of these test outputs.
