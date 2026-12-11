# Video removal

[![Watch the final demo](.github/final_demo_thumb.png)](final_demo.mov)

*Click the preview above to open or download [final_demo.mov](final_demo.mov).*

### Redacted video from demo

[![Redacted video from demo](.github/redacted_thumb.png)](redacted.mp4)

*Click the preview above to open or download [redacted.mp4](redacted.mp4).*

### Final report

Read the final report: [CIS_5810_Redactor_Report.pdf](CIS_5810_Redactor_Report.pdf)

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

## Run the app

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
