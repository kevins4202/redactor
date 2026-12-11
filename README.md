# Video removal

[![Watch the final demo](.github/final_demo_thumb.png)](final_demo.mov)

*Click the preview above to open or download [final_demo.mov](final_demo.mov).*

Remove up to five objects using text or selection boxes. Grounding DINO finds
text-selected objects, SAM 2.1 Base+ tracks their masks with occlusion recovery,
and OpenCV reconstructs the background from other frames.

## Setup

Requires Python 3.11–3.13 and FFmpeg. Run from this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python scripts/setup_models.py
```

## GUI

```sh
source .venv/bin/activate
python app.py
```

Open http://127.0.0.1:8766. Upload a video, draw boxes or enter a description,
preview the masks, then remove the objects. Videos and flagged frames appear on
the right. Clicking a flagged frame seeks both videos to that moment.

The example button loads the original dog video. Uploads and outputs are saved
in `output/studio/`. Models and the Python environment stay in `models/` and
`.venv/`; these runtime folders are ignored by Git.

Original videos: [dog](examples/dog.mp4) and [crosswalk](examples/crosswalk.mp4).

## Command line

```sh
python scripts/remove_object.py clip.mp4 --text "person in red" -o output/removed.mp4
python scripts/remove_object.py clip.mp4 --box 40 50 180 300 -o output/removed.mp4
python scripts/remove_object.py clip.mp4 --targets targets.json -o output/removed.mp4
```

Boxes use original-video pixel coordinates. A multi-object selection file contains:

```json
{"coordinate_space":"pixels","targets":[
  {"id":"1","box":[40,50,180,300]},
  {"id":"2","box":[220,60,330,290]}
]}
```

Selections can also use `"coordinate_space":"normalized"` with values from 0 to 1.
Each run saves the MP4, a JSON tracking/review report, and masks in a companion
`-assets` folder. Use `--overwrite` to replace an existing output.

## Limits

Use one shot, at most 300 frames, with all selected objects visible at the start.
Output is capped at 640 pixels wide. Moving backgrounds, occlusions and unseen
background can leave artifacts. Review flags can miss tracking errors.

## Tests

```sh
python -m pytest -p no:capture -q
REDACTOR_MODEL_TESTS=1 python -m pytest -p no:capture -q tests/test_sam_backend.py
```

The first command covers selection, reconstruction, recovery and the GUI server.
The second also runs SAM on movement, scale changes, occlusion and two crossing
objects. It requires the downloaded model and uses the available GPU.
