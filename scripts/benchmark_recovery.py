"""Matched Base+ occlusion comparison with/without recovery, using identical prompts."""
import json
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tests'))
import cv2
import numpy as np
from tracking_fixtures import synthetic_sequence
from redactor.sam_backend import VideoSegmenter
from redactor.types import TargetPrompt, mask_box
from redactor.video import VideoWriter

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT/'output/recovery-check'
    frames_dir = output/'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    sequence = synthetic_sequence('occlusion')
    for i, frame in enumerate(sequence.frames):
        cv2.imwrite(str(frames_dir/f'{i:06d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY,100])
    prompt = TargetPrompt('target', 0, box=mask_box(sequence.masks[0]))
    visible = [i for i, mask in enumerate(sequence.masks) if mask.any()]
    fully_hidden = [i for i, mask in enumerate(sequence.masks) if not mask.any()]
    reappears = max(fully_hidden)+1
    report = {'platform':platform.platform(), 'frames':len(sequence.frames), 'reappears':reappears,
              'protocol':'same Base+, 512 internal pixels, initial tight box, identical frames; no later labels supplied', 'runs':[]}
    predictions = []
    for enabled in [False, True]:
        model = VideoSegmenter(recover=enabled)
        masks = [None]*len(sequence.frames)
        started = time.perf_counter()
        try:
            for i, mask, stability in model.propagate(frames_dir, [prompt], sequence.frames[0].shape[:2]):
                masks[i] = mask
            rows = []
            for i in visible:
                a,b = masks[i]>0, sequence.masks[i]>0
                covered = cv2.dilate(masks[i],np.ones((7,7),np.uint8))>0
                rows.append({'frame':i,'iou':float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))),
                             'uncovered':float(np.count_nonzero(b&~covered)/np.count_nonzero(b))})
            post = [row for row in rows if row['frame']>=reappears]
            run = {'recovery':enabled,'model':model.metadata,'seconds':time.perf_counter()-started,
                   'mean_iou':float(np.mean([row['iou'] for row in rows])),
                   'mean_uncovered':float(np.mean([row['uncovered'] for row in rows])),
                   'post_occlusion_iou':float(np.mean([row['iou'] for row in post])),
                   'post_occlusion_uncovered':float(np.mean([row['uncovered'] for row in post])),
                   'recovery_events':model.recovery_events.copy(),'per_frame':rows}
            report['runs'].append(run)
            predictions.append(masks)
            np.savez_compressed(output/('recovery.npz' if enabled else 'baseline.npz'),masks=np.stack(masks))
            print(json.dumps({k:v for k,v in run.items() if k!='per_frame'}),flush=True)
            (ROOT/'results/recovery-integration.json').write_text(json.dumps(report,indent=2)+'\n')
        finally:
            model.close()
    with VideoWriter(output/'comparison.mp4',output/'unused.mp4',30,(1080,240),overwrite=True,audio=False) as writer:
        for i, frame in enumerate(sequence.frames):
            panels = [frame.copy()]
            for masks in predictions:
                edited = frame.copy()
                edited[masks[i]>0] = (0,0,0)
                panels.append(edited)
            for image, title in zip(panels,['Input','SAM 2','SAM 2 + recovery']):
                cv2.putText(image,title,(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
            writer.write(np.hstack(panels))
    report['complete'] = True
    (ROOT/'results/recovery-integration.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
