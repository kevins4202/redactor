# Text-guided video object removal

Draw boxes around objects, or describe one for Grounding DINO to select. SAM 2 tracks each mask, and our
OpenCV pipeline reconstructs the background from other frames. Unrecoverable
pixels use spatial inpainting. No generative video model is used.

## Simple interface

```sh
source .venv/bin/activate
python app.py
```

Open **http://127.0.0.1:8766**.
Selection controls are on the left; original/output videos and flagged sections
are on the right. Small screens use a stacked layout.

1. Upload a video, or try the controlled occlusion example.
2. Draw a box around each object on the first frame (up to five). Alternatively, describe one object.
3. Click **Preview masks** and check the colored masks. Click an object's × to remove a box and redraw it if needed.
4. Click **Remove selected objects**. Preview or download the result, then inspect the flagged sections below it. Clicking a thumbnail seeks both videos to that moment.

Boxes take priority over text. Changing a selection requires another mask preview.
If the browser cannot play the original codec, the app automatically makes
a temporary H.264 preview. Removal still uses the untouched original video.
Processing stays local and uses the same pipeline as the command line.
Use one short shot (up to 300 frames) with every selected object visible at the start.
Recovery runs independently when a target is lost: a conservative appearance search
re-prompts SAM and continues tracking. No extra controls are needed. Recovery events
and per-frame tracking states are recorded in the output JSON. Missing or unstable masks,
abrupt size/motion changes, overlapping target boxes, recovery, and weak background support
produce review hints. These can miss errors and can also flag correct frames.
All selected masks are combined before reconstruction, including when excluding objects
from source frames, so another selected object cannot become replacement background.
Only one video processes at a time. Uploads and outputs stay in `output/studio`.
Keep the server running until processing finishes; sessions reset on restart.

This checkout launches the simple removal interface above. The original selection/review
UI is preserved in Git history at commit `4f60002`. The historical
[midterm report](docs/latex/midterm_report.pdf) and its sources remain under `docs/latex/`.

## Run

Run commands from this project folder. Python 3.11-3.13 and FFmpeg are required.

```sh
source .venv/bin/activate
python -m pip install -e ".[test]"
python scripts/remove_object.py examples/crosswalk.mp4 \
  --text "woman wearing a white skirt" -o output/example.mp4
```

For a fresh machine, first create the environment and install the tracking model:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python scripts/setup_models.py
```

The text detector downloads its pinned weights on first use. CUDA or the Mac GPU
is selected automatically for SAM; local processing can be slow. Footage stays on
the machine running the program.

Inspect `output/example-assets/selection.jpg` to check that the correct object was
selected. That folder contains the selection record, portable `targets.json`, combined
`masks.npz`, and per-object `object-masks.npz`.
Normal runs generate only the final reconstruction; comparisons belong in the benchmark.
`output/example.mp4` is the final reconstruction; `output/example.json` records
settings and observation support. Add `--overwrite` to replace existing outputs.

For an easier example:

```sh
python scripts/remove_object.py examples/dog.mp4 --text dog -o output/dog.mp4
```

Instead of text, use `--box x1 y1 x2 y2` in original source coordinates. `--masks`
reuses original-resolution masks for controlled reconstruction comparisons.
For multiple objects, use `--targets targets.json` with original-pixel boxes:

```json
{"coordinate_space":"pixels","targets":[
  {"id":"1","box":[34,76,95,183]},
  {"id":"2","box":[265,76,326,183]}
]}
```

`coordinate_space: "normalized"` also accepts coordinates between 0 and 1. Each
object needs a unique string ID. The saved `targets.json` can be reused directly.

## Results and tests

[Open the completed demos](results/demo.html) · [Read the measured results](results/README.md)

[Multiple-object GUI and occlusion validation](results/multiple-object-validation.md)

```sh
python scripts/benchmark_removal.py
python -m pytest -p no:capture -q
REDACTOR_MODEL_TESTS=1 python -m pytest -p no:capture -q
```

The first test command skips the optional actual-model tests. The benchmark
compares spatial filling, unaligned temporal reconstruction, and aligned temporal
reconstruction with identical masks. It evaluates background reconstruction,
not the proposal's tracking IoU/leakage tests.

## Files

```text
redactor/   selection, tracking, reconstruction, video I/O
scripts/    run removal, reconstruction/runtime benchmarks, model setup
tests/     focused reconstruction and model tests
examples/   crosswalk and dog clips, existing annotations
results/    current measurements, report, demo page
reference/  proposal and supplied past-project examples
output/     current demos and benchmark videos (ignored)
models/     downloaded model source and weights (ignored)
```

The old multi-option browser app, classical trackers, duplicate reports, and promotional-video
project have been removed from this branch. Their tracked versions remain in Git
history. Completed demos are under `output/demos/`; current benchmark videos are under
`output/benchmarks/`. Older generated runs and intermediates have been deleted.

This is a short-clip prototype: up to five targets visible in the first frame, one shot,
at most 300 frames, and output capped at 640 pixels wide. Text uses the highest
scoring first-frame candidate and can be wrong. Reconstruction uses background
alignment and a masked temporal median; moving bystanders, parallax, seams,
shadows, and never-visible background remain limitations. Temporal source
optimization and separate seam blending are not implemented.

## Runtime settings

Normal processing uses at most eight reconstruction sources and CPU parallelism.
On macOS OpenCV uses GCD's automatic pool; its reported thread count is not a
fixed cap. On other builds the request is capped at four threads.
SAM runs at 512 internal pixels, using float16 autocast on Metal and bfloat16
on CUDA. Output remains capped at 640 pixels wide. Text weights load from the
local cache first. Startup and model inference can still be slow on a laptop.

SAM Tiny was tested but rejected as the default because it removed nearby people
in the crosswalk. Base+ remains the normal model. See [runtime measurements](results/runtime.md).

The original reconstruction benchmark explicitly retains 17 sources for historical
comparability. `python scripts/benchmark_runtime.py` measures the new settings;
it additionally requires the official Tiny checkpoint at
`models/sam2.1_hiera_tiny.pt`. Neither command changes the normal model.

## Occlusion recovery validation

`python scripts/benchmark_recovery.py` runs a paired Base+ comparison on the
90-frame pillar clip, with identical frames and initial box. It records tracking
IoU and uncovered target pixels after the removal pipeline's 3-pixel expansion.
The first matched run improved mean IoU from 0.455 to 0.741; see
[the integration results](results/recovery-integration.json). These are controlled
fixture results, separate from the earlier Tiny tracking benchmark.

The example link uses a controlled dog-photo composite moving behind a pillar,
not natural occlusion footage; its construction and exact masks are in
`examples/occlusion.json` and `examples/occlusion-truth.npz`. The GUI was verified
through selection, processing, playable preview, and download. SAM did not need
re-detection on that example. The natural dog clip still loses the target during
a large pose change; no improvement on that failure is claimed.

The frozen appearance search rejects weak and ambiguous candidates. It still
needs enough of the original appearance to reappear, does not repair confident
wrong-person tracking, and is not a general identity model. Recovery is applied
before masks are used for reconstruction; missed frames can still expose the target.
