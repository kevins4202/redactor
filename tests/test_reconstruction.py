import cv2
import numpy as np
import pytest

from redactor.reconstruction import BackgroundReconstructor


def test_hidden_pixels_never_used_and_outside_unchanged():
    rng = np.random.default_rng(10)
    background = rng.integers(0, 256, (96, 144, 3), dtype=np.uint8)
    frames, masks = [], []
    for x in (10, 50, 90, 110):
        mask = np.zeros(background.shape[:2], np.uint8)
        mask[30:60, x:x+15] = 255
        frame = background.copy()
        frame[mask > 0] = (0, 0, 255)
        frames.append(frame)
        masks.append(mask)
    model = BackgroundReconstructor(frames, masks)
    # Known static-camera geometry isolates mask exclusion from feature matching.
    model.alignment = lambda source,target: np.eye(3)
    result = model.reconstruct(1)
    assert np.array_equal(result.image, background)
    assert result.observed[masks[1] > 0].all()
    assert np.array_equal(result.image[masks[1] == 0], frames[1][masks[1] == 0])


def test_permanent_hole_is_not_claimed_observed():
    frame = np.full((64, 96, 3), 70, np.uint8)
    mask = np.zeros((64, 96), np.uint8)
    mask[20:40, 30:50] = 255
    frame[mask > 0] = 200
    result = BackgroundReconstructor([frame]*4, [mask]*4).reconstruct(0)
    assert not result.observed.any()
    assert not result.source_count.any()
    assert np.array_equal(result.image[mask == 0], frame[mask == 0])


def test_all_selected_objects_are_excluded_from_replacement_sources():
    rng = np.random.default_rng(581)
    background = rng.integers(30,180,(96,144,3),dtype=np.uint8)
    frames,unions = [],[]
    # The second object visits the first object's old position. Neither color
    # should be copied as background when both objects are selected.
    for left,right in [(10,45),(45,10),(80,110),(110,80)]:
        frame = background.copy()
        masks = []
        for x,color in [(left,(0,0,255)),(right,(255,0,0))]:
            mask = np.zeros(background.shape[:2],np.uint8)
            mask[30:60,x:x+15] = 255
            frame[mask>0] = color
            masks.append(mask)
        frames.append(frame)
        unions.append(cv2.bitwise_or(*masks))
    model = BackgroundReconstructor(frames,unions)
    model.alignment = lambda source,target: np.eye(3)
    for index in range(len(frames)):
        result = model.reconstruct(index)
        assert np.array_equal(result.image,background)
        assert result.observed[unions[index]>0].all()


def test_alignment_recovers_known_camera_translation():
    rng = np.random.default_rng(11)
    background = rng.integers(0, 256, (160, 240, 3), dtype=np.uint8)
    matrix = np.float32([[1, 0, 8], [0, 1, 4]])
    moved = cv2.warpAffine(background, matrix, (240, 160))
    masks = [np.zeros((160, 240), np.uint8)]*2
    model = BackgroundReconstructor([background, moved], masks)
    estimate = model.alignment(0, 1)
    assert estimate is not None
    points = np.float32([[[50, 50], [100, 100], [180, 70]]])
    predicted = cv2.perspectiveTransform(points, estimate)
    assert np.max(np.abs(predicted-(points+[8, 4]))) < 1.5


def test_validation():
    with pytest.raises(ValueError):
        BackgroundReconstructor([], [])


def test_removal_cli_combines_targets_and_preserves_source(tmp_path,monkeypatch):
    import hashlib
    import json
    import sys
    from redactor import sam_backend
    from redactor.video import VideoReader, VideoWriter
    from scripts import remove_object

    source = tmp_path/'source.mp4'
    truth = {'1':[],'2':[]}
    with VideoWriter(source, tmp_path/'unused.mp4', 3, (96, 64), audio=False) as writer:
        for t in range(3):
            frame = np.full((64, 96, 3), 80, np.uint8)
            for name,x,color in [('1',10+t*20,(0,0,200)),('2',70-t*20,(200,0,0))]:
                mask = np.zeros((64,96),np.uint8)
                mask[20:40,x:x+12] = 255
                frame[mask>0] = color
                truth[name].append(mask)
            writer.write(frame)
    class Segmenter:
        device = 'cpu'
        metadata = {'name':'test segmenter','image_size':512}
        recovery_events,tracking_log = [],[]
        def propagate_objects(self,directory,prompts,shape):
            assert [p.instance_id for p in prompts]==['1','2'] and shape==(64,96)
            for i in range(3):yield i,{name:(values[i],1.) for name,values in truth.items()}
        def close(self):pass
    monkeypatch.setattr(sam_backend,'VideoSegmenter',Segmenter)
    selections = tmp_path/'targets.json'
    selections.write_text(json.dumps({'coordinate_space':'pixels','targets':[
        {'id':'1','box':[10,20,22,40]},{'id':'2','box':[70,20,82,40]}]}))
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path/'removed.mp4'
    monkeypatch.setattr(sys,'argv',['remove_object.py',str(source),'--targets',str(selections),'-o',str(output)])
    remove_object.main()
    report = json.loads(output.with_suffix('.json').read_text())
    assert report['complete'] and report['frames'] == 3
    assert report['target_ids']==['1','2']
    assert report['maximum_source_candidates'] == 8
    assert report['opencv_threads'] >= 1
    parallel = report['opencv_parallelism']
    assert parallel['requested'] == -1 if parallel['backend'] == 'GCD' else 1 <= parallel['requested'] <= 4
    assert not (tmp_path/'removed-assets'/'comparison.mp4').exists()
    assert report['timings']['reconstruction_seconds'] >= 0
    with np.load(tmp_path/'removed-assets'/'masks.npz') as saved:
        assert saved['packed'].shape == (3, 64, 12)
        assert int(saved['width']) == 96
        combined = np.unpackbits(saved['packed'],axis=-1)[:,:,:96]>0
        assert np.array_equal(combined,np.stack(truth['1'])|np.stack(truth['2'])>0)
    with np.load(tmp_path/'removed-assets'/'object-masks.npz') as saved:
        assert saved['target_ids'].tolist()==['1','2']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    with VideoReader(output) as reader:
        assert len(list(reader)) == 3
    monkeypatch.setattr(sys,'argv',['remove_object.py',str(source),'--targets',str(selections),'-o',str(source),'--overwrite'])
    with pytest.raises(ValueError,match='Input and output must differ'):remove_object.main()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
