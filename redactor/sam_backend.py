"""SAM 2.1 Base+ tracking, with Tiny retained for matched evaluation."""

from contextlib import nullcontext
import hashlib
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from .types import mask_box
from .recovery import AppearanceRecovery


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt", "SAM 2.1 Tiny"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt", "SAM 2.1 Base+"),
}
SAM_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"


def prompt_box(prompt, shape):
    selection = prompt.selection(shape)
    return np.asarray(prompt.box if prompt.box is not None else mask_box(selection), np.float32)


def check_cancelled(cancelled):
    if cancelled and cancelled():
        raise RuntimeError("Processing cancelled")


class FrameStore:
    """Keep at most two normalized frames resident instead of the entire clip."""

    def __init__(self, directory, image_size):
        import torch
        self.paths = sorted(Path(directory).glob('*.jpg'))
        self.image_size = image_size
        self.mean = torch.tensor([.485, .456, .406], dtype=torch.float32)[:, None, None]
        self.std = torch.tensor([.229, .224, .225], dtype=torch.float32)[:, None, None]
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from sam2.utils.misc import _load_img_as_tensor
        if index not in self.cache:
            image, _, _ = _load_img_as_tensor(str(self.paths[index]), self.image_size)
            self.cache[index] = (image.float() - self.mean) / self.std
            if len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]


class VideoSegmenter:
    def __init__(self, variant="base_plus", image_size=512, mps_half=True, recover=True):
        config, filename, name = MODELS[variant]
        checkpoint = ROOT / "models" / filename
        try:
            import torch
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as error:
            raise RuntimeError("Install the tracking model with python scripts/setup_models.py first.") from error
        if not checkpoint.is_file():
            raise RuntimeError("Model weights are missing. Run python scripts/setup_models.py first.")
        if torch.__version__.split("+")[0] != "2.7.1":
            raise RuntimeError("Use the tested model runtime: python -m pip install -r requirements-lock.txt")
        self.torch = torch
        self.mps_half = mps_half
        self.recover = recover
        self.recovery_events = []
        self.tracking_log = []
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.predictor = build_sam2_video_predictor(
            config, str(checkpoint), device=self.device,
            apply_postprocessing=False,
            hydra_overrides_extra=[
                f"++model.image_size={image_size}",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            ],
        )
        # Corrections to already tracked frames must remain conditioning frames.
        self.predictor.add_all_frames_to_correct_as_cond = True
        with checkpoint.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        self.metadata = {"name": name, "config": config,
                         "checkpoint_sha256": checksum, "source_revision": SAM_REVISION,
                         "recovery": "appearance search after two missing/unreliable masks" if recover else None,
                         "device": self.device, "image_size": image_size, "precision": "float16" if self.device == "mps" and mps_half else "bfloat16" if self.device == "cuda" else "float32", "torch": torch.__version__}

    def context(self):
        if self.device == "cuda":
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        if self.device == "mps" and self.mps_half:
            return self.torch.autocast("mps", dtype=self.torch.float16)
        return nullcontext()

    def propagate(self, frame_dir, prompts, shape, cancelled=None):
        """Yield each frame once; recover a lost target before reconstructing its frame."""
        state = None
        self.recovery_events = []
        self.tracking_log = []
        if not prompts:
            raise ValueError("Supply at least one target prompt")
        with self.torch.inference_mode(), self.context():
            try:
                check_cancelled(cancelled)
                images = FrameStore(frame_dir, self.predictor.image_size)
                with tempfile.TemporaryDirectory(prefix='redactor-initialize-') as directory:
                    shutil.copyfile(images.paths[0], Path(directory) / '000000.jpg')
                    state = self.predictor.init_state(directory, offload_video_to_cpu=True,
                                                       offload_state_to_cpu=True)
                state['images'] = images
                state['num_frames'] = len(images)
                for prompt in prompts:
                    check_cancelled(cancelled)
                    box = prompt_box(prompt, shape)
                    self.predictor.add_new_points_or_box(state, prompt.frame_index, 1, box=box)
                start = min(prompt.frame_index for prompt in prompts)
                prompt_frames = {prompt.frame_index for prompt in prompts}
                for reverse in ([False, True] if start > 0 else [False]):
                    yield from self._propagate_direction(state, images, start, reverse, prompt_frames, cancelled)
            finally:
                if state is not None:
                    self.predictor.reset_state(state)
                    state.clear()

    def _mask(self, ids, logits):
        scores = logits[ids.index(1), 0].float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise RuntimeError("The tracking model returned invalid values; no final video was published")
        mask = (scores > 0).astype(np.uint8) * 255
        stability = np.count_nonzero(scores > 1) / max(1, np.count_nonzero(scores > -1))
        return mask, float(stability)

    def _propagate_direction(self, state, images, start, reverse, prompt_frames, cancelled):
        reference = None
        missing = 0
        iterator = self.predictor.propagate_in_video(state, start_frame_idx=start, reverse=reverse)
        try:
            while True:
                try:
                    index, ids, logits = next(iterator)
                except StopIteration:
                    break
                check_cancelled(cancelled)
                mask, stability = self._mask(ids, logits)
                reliable = bool(mask.any()) and stability >= .5
                frame = None
                if self.recover:
                    frame = cv2.imread(str(images.paths[index]))
                    if frame is None:
                        raise RuntimeError("Could not read a recovery frame")
                    if reliable and (reference is None or index in prompt_frames):
                        reference = AppearanceRecovery(frame, mask)
                    missing = 0 if reliable else missing+1
                recovered = False
                if self.recover and reference is not None and missing >= 2:
                    candidate, score = reference.search(frame)
                    if candidate is not None:
                        # Close the old generator before editing SAM's inference state.
                        iterator.close()
                        self.predictor.add_new_mask(state, index, 1, candidate > 0)
                        iterator = self.predictor.propagate_in_video(state, start_frame_idx=index, reverse=reverse)
                        corrected_index, ids, logits = next(iterator)
                        if corrected_index != index:
                            raise RuntimeError("SAM returned the wrong recovery frame")
                        mask, stability = self._mask(ids, logits)
                        overlap = np.count_nonzero((mask > 0) & (candidate > 0)) / max(1, np.count_nonzero(mask))
                        recovered = bool(mask.any()) and stability >= .5 and overlap >= .5
                        if not recovered:
                            raise RuntimeError('Recovery could not confirm the target; no final video was published')
                        if recovered:
                            missing = 0
                            self.recovery_events.append({'frame': index, 'reverse': reverse,
                                                         'match_score': float(score)})
                            print('recovered target at frame', index, flush=True)
                if reference is not None and mask.any() and stability >= .5:
                    reference.area = np.count_nonzero(mask)
                if reverse and index == start:
                    continue
                self.tracking_log.append({'frame': index, 'state': 'recovered' if recovered else
                                          'tracking' if mask.any() and stability >= .5 else 'missing',
                                          'mask_pixels': int(np.count_nonzero(mask)), 'stability': stability})
                yield index, mask, stability
        finally:
            iterator.close()

    def close(self):
        del self.predictor
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
        elif self.device == "mps":
            self.torch.mps.empty_cache()
