from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from redactor.recovery import AppearanceRecovery
from redactor.sam_backend import VideoSegmenter


def scene(positions):
    rng = np.random.default_rng(581)
    frame = np.full((100, 180, 3), 30, np.uint8)
    texture = rng.integers(80, 230, (32, 22, 3), dtype=np.uint8)
    masks = []
    for x in positions:
        frame[30:62, x:x+22] = texture
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[30:62, x:x+22] = 255
        masks.append(mask)
    return frame, masks


def test_appearance_search_moves_but_rejects_hidden_and_lookalikes():
    first, (mask,) = scene([10])
    reference = AppearanceRecovery(first, mask)
    moved, (truth,) = scene([120])
    found, score = reference.search(moved)
    assert score > .99 and np.array_equal(found, truth)
    hidden, _ = scene([])
    assert reference.search(hidden)[0] is None
    lookalikes, _ = scene([10, 120])
    assert reference.search(lookalikes)[0] is None
    assert np.array_equal(reference.template, first[30:62, 10:32])


@pytest.mark.parametrize('confirm', [True, False])
def test_restart_keeps_correction_and_yields_each_frame_once(tmp_path, confirm):
    import torch
    first, (mask,) = scene([10])
    hidden, _ = scene([])
    last, (moved,) = scene([120])
    frames = [first, hidden, hidden, last, last]
    for i, frame in enumerate(frames):
        # Use PNG here to isolate correction mechanics from JPEG artifacts.
        cv2.imwrite(str(tmp_path/f'{i}.png'), frame)
    class Predictor:
        active = False
        def propagate_in_video(self, state, start_frame_idx, reverse):
            self.active = True
            try:
                for i in range(start_frame_idx, len(frames)):
                    current = mask if i == 0 else moved if state.get('corrected') and i >= 3 and confirm else np.zeros_like(mask)
                    logits = torch.from_numpy(np.where(current>0, 4., -4.).astype(np.float32))[None,None]
                    yield i, [1], logits
            finally:
                self.active = False
        def add_new_mask(self, state, index, obj_id, candidate):
            assert not self.active and index == 3
            assert np.array_equal(candidate, moved > 0)
            state['corrected'] = True
    model = object.__new__(VideoSegmenter)
    model.predictor = Predictor()
    model.recover = True
    model.recovery_events, model.tracking_log = [], []
    images = SimpleNamespace(paths=[tmp_path/f'{i}.png' for i in range(len(frames))])
    state = {}
    if not confirm:
        with pytest.raises(RuntimeError, match='could not confirm'):
            list(model._propagate_direction(state, images, 0, False, {'one':{0}}, None, {'one':1}))
        assert not model.predictor.active
        return
    results = list(model._propagate_direction(state, images, 0, False, {'one':{0}}, None, {'one':1}))
    assert [i for i, _ in results] == list(range(5))
    assert np.array_equal(results[3][1]['one'][0], moved) and np.array_equal(results[4][1]['one'][0], moved)
    assert [event['frame'] for event in model.recovery_events] == [3]
    assert [row['state'] for row in model.tracking_log] == ['tracking','missing','missing','recovered','tracking']
    assert not model.predictor.active


def test_empty_reference_rejected():
    frame, _ = scene([])
    with pytest.raises(ValueError):
        AppearanceRecovery(frame, np.zeros(frame.shape[:2], np.uint8))
