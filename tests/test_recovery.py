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


def test_partial_masks_are_completed_only_after_a_loss():
    from redactor.recovery import complete_partial_masks
    frames, full, partial, rows = [], [], [], []
    for i in range(20):
        frame, (mask,) = scene([10 + 6*i])
        body = mask.copy()
        body[30:42] = 0  # the tracker misses the top of the target, like a missing head
        hidden = 12 <= i < 16
        tracked = np.zeros_like(mask) if hidden else body if i >= 16 else mask
        frames.append(frame); full.append(mask); partial.append(tracked)
        rows.append({'frame': i, 'target_id': 'a', 'mask_pixels': int(np.count_nonzero(tracked)),
                     'stability': 0. if hidden else 1.})
    completed, events = complete_partial_masks(frames, {'a': partial}, rows)
    assert [e['frame'] for e in events] == [16, 17, 18, 19]
    for i in range(16, 20):
        assert np.array_equal(completed['a'][i] > 0, full[i] > 0)
    # Without a loss first, a small mask is left alone (it could be a real change in scale).
    unchanged, events = complete_partial_masks(frames[:12] + frames[16:], {'a': partial[:12] + partial[16:]},
                                               [dict(r, frame=n) for n, r in enumerate(rows[:12] + rows[16:])])
    assert not events
