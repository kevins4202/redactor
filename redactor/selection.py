"""Validate first-frame targets and share the same selection between preview and export."""
import json
import math

import cv2
import numpy as np

from .types import TargetPrompt

MAX_TARGETS = 5
COLORS = [(55, 185, 95), (235, 135, 45), (165, 85, 220), (30, 190, 220), (210, 90, 100)]


def working_size(width, height):
    scale = min(1., 640 / width)
    return max(2, round(width*scale/2)*2), max(2, round(height*scale/2)*2)


def target_spec(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError) as error:
            raise ValueError('Invalid target selections') from error
    if not isinstance(value, dict) or value.get('coordinate_space') not in ('pixels', 'normalized'):
        raise ValueError('Selections need a pixels or normalized coordinate space')
    targets = value.get('targets')
    if not isinstance(targets, list) or not 1 <= len(targets) <= MAX_TARGETS:
        raise ValueError(f'Select between 1 and {MAX_TARGETS} objects')
    ids = set()
    for item in targets:
        if not isinstance(item, dict):
            raise ValueError('Invalid target selection')
        name, box = item.get('id'), item.get('box')
        if not isinstance(name, str) or not name or len(name) > 64 or name in ids:
            raise ValueError('Each selected object needs a unique ID')
        ids.add(name)
        if not isinstance(box, list) or len(box) != 4 or any(isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(x) for x in box):
            raise ValueError('Each box needs four finite coordinates')
        if box[2] <= box[0] or box[3] <= box[1] or min(box) < 0:
            raise ValueError('Draw a box with positive width and height')
        if value['coordinate_space'] == 'normalized' and max(box) > 1:
            raise ValueError('Normalized boxes must stay inside the frame')
    return value


def select_targets(frame, source_shape, spec=None, text=''):
    """Return working-resolution prompts and a portable normalized selection."""
    height, width = frame.shape[:2]
    if spec is None:
        from .grounding import ground_target
        info = ground_target(frame, text)
        x1,y1,x2,y2 = info['selected']['box']
        spec = {'coordinate_space':'normalized', 'targets':[{'id':'1','box':[x1/width,y1/height,x2/width,y2/height]}]}
        # Clamp detector boxes to the image before applying shared validation.
        spec['targets'][0]['box'] = [float(np.clip(x,0,1)) for x in spec['targets'][0]['box']]
    else:
        info = {'source':'manual boxes'}
    spec = target_spec(spec)
    sh,sw = source_shape
    normalized, prompts = [], []
    for item in spec['targets']:
        box = np.asarray(item['box'], dtype=float)
        if spec['coordinate_space'] == 'pixels':
            if box[2] > sw or box[3] > sh:
                raise ValueError('Selection box is outside the original video')
            box /= [sw,sh,sw,sh]
        working = box * [width,height,width,height]
        if min(working[2:]-working[:2]) < 2:
            raise ValueError('Draw a larger box around the object')
        prompts.append(TargetPrompt(item['id'],0,box=tuple(working)))
        normalized.append({'id':item['id'],'box':box.tolist()})
    canonical = {'version':1,'coordinate_space':'normalized','targets':normalized}
    info['targets'] = canonical['targets']
    return prompts, info, canonical


def image_url(image):
    import base64
    ok, encoded = cv2.imencode('.png',image)
    if not ok:
        raise RuntimeError('Could not create the first-frame preview')
    return 'data:image/png;base64,'+base64.b64encode(encoded).decode()


def first_frame(path):
    """Decode once on the server, independent of browser video-codec support."""
    from .video import VideoReader
    with VideoReader(path) as reader:
        if reader.count>300:
            raise ValueError('Use a short clip with at most 300 frames')
        try:
            _, frame = next(iter(reader))
        except StopIteration as error:
            raise ValueError('Video has no readable frames') from error
        source_shape = frame.shape[:2]
        frame = cv2.resize(frame, working_size(reader.width, reader.height))
    return frame, source_shape


def preview_selection(path, spec=None, text=''):
    """Preview the first-frame masks; never consume annotations or later frames."""
    from pathlib import Path
    import tempfile
    from .sam_backend import VideoSegmenter
    frame, source_shape = first_frame(path)
    prompts, info, canonical = select_targets(frame, source_shape, spec, text)
    model = VideoSegmenter()
    try:
        with tempfile.TemporaryDirectory(prefix='removal-mask-preview-') as directory:
            cv2.imwrite(str(Path(directory)/'000000.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,100])
            outputs = model.preview(directory,prompts)
    finally:
        model.close()
    overlay = frame.copy()
    for offset,prompt in enumerate(prompts):
        mask, stability = outputs[prompt.instance_id]
        if not mask.any():
            raise ValueError(f'No object mask found for selection {offset+1}. Redraw its box.')
        color = np.array(COLORS[offset],np.uint8)[::-1]  # shared colors are RGB
        overlay[mask>0] = (.60*overlay[mask>0]+.40*color).astype(np.uint8)
    return {'selection':canonical,'image':image_url(overlay),'frame':image_url(frame),
            'width':frame.shape[1],'height':frame.shape[0],
            'objects':[{'id':name,'pixels':int(np.count_nonzero(mask)),'stability':stability}
                       for name,(mask,stability) in outputs.items()]}
