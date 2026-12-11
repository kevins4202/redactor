# Multiple-object removal validation

Validated locally on the M2 GPU on December 10, 2026. Full measurements and settings
are in [the run record](multiple-object-validation.json).

The interface now supports up to five first-frame boxes, a SAM mask preview before
export, and clickable warnings after export. Text selection still uses Grounding
DINO to suggest one box. Every selected object keeps its own SAM ID and appearance
recovery state. Reconstruction excludes the union of all selected masks from both
source and output frames.

## Checks

- 28 regular test cases passed. Six optional model cases also passed: preprocessing,
  forward/backward tracking, scale with correction, pillar occlusion, two-object
  crossing, and two-object crossing behind a pillar.
- A separate actual-model check confirmed that both preview masks exactly equal
  their exported first-frame masks. Preview now finalizes all SAM conditioning
  masks instead of displaying temporary interactive predictions.
- Browser checks covered visible first-frame loading, drawing in either direction,
  two boxes, mask approval, export, playable output, warning thumbnails, synchronized
  seeking, and invalidating approval after a box is removed.
- The text-only workflow also completed through the normal GUI: Grounding DINO
  selected the dog, the SAM preview covered it, and the exported five-second clip
  played in the browser. Export took 94.2 seconds; first-frame preview is additional.
- A reconstruction test verifies that neither selected object can be copied into
  the other's hole as replacement background.

## Controlled GUI demonstration

Two differently textured pedestrians cross behind a fixed pillar. This is a
controlled synthetic fixture with exact visible masks, separate from proposal and
midterm benchmark results. The GUI boxes were drawn by hand. Exact masks were used
only to score the output.

| Target | Mean IoU on visible frames | Mean IoU on final ten frames |
| --- | ---: | ---: |
| Red pedestrian | 0.753 | 0.937 |
| Blue pedestrian | 0.872 | 0.936 |

Both IDs follow the original target after crossing. The four-second, 60-frame
export took 53.6 seconds, including model loading, tracking, reconstruction, and
encoding. First-frame preview time is additional. Three review sections cover
missing masks near the occlusion and an abrupt mask movement. In this particular
GUI run SAM reacquired the targets without an appearance-search correction; the
model tests and an earlier GUI run also exercised confirmed recovery corrections.

Local artifacts:

- [Before/after video](../output/multi-object-validation/comparison.mp4)
- [Edited video](../output/multi-object-validation/two-objects-removed.mp4)
- [Original/masks/output contact sheet](../output/multi-object-validation/contact-sheet.jpg)

## Natural footage check and limits

An additional two-person removal on the first 90 frames of the real crosswalk clip
completed in 79.6 seconds. This is a visual smoke test, without new quantitative
ground truth. The small distant target is intermittently unstable and is flagged.
Moving people and vehicles still contaminate the replacement background, leaving
visible smearing. Multiple selection does not fix these existing reconstruction
limitations.

Warnings are heuristics, not calibrated confidence or automatic corrections.
Confident wrong-person masks can escape detection. All selected objects must be
visible on the first frame; scene cuts and long clips remain unsupported.

Reproduce the model checks from the project directory:

```sh
source .venv/bin/activate
python -m pytest -p no:capture -q
REDACTOR_MODEL_TESTS=1 python -m pytest -p no:capture -q tests/test_sam_backend.py
```
