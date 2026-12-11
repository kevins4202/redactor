"""Conservative appearance search used only after the video tracker loses a target."""
import cv2
import numpy as np

from .types import mask_box


class AppearanceRecovery:
    """Freeze a prompted appearance; only the size estimate follows later masks."""

    def __init__(self, frame, mask):
        x1, y1, x2, y2 = mask_box(mask)
        if x2 <= x1 or y2 <= y1:
            raise ValueError('A recovery reference needs a nonempty mask')
        self.template = frame[y1:y2, x1:x2].copy()
        self.template_mask = mask[y1:y2, x1:x2].copy()
        self.initial_area = np.count_nonzero(mask)
        self.area = self.initial_area
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1], mask, [30, 32], [0, 180, 0, 256])
        histogram = cv2.GaussianBlur(histogram, (3, 3), 0)
        self.histogram = cv2.normalize(histogram, None, 0, 255, cv2.NORM_MINMAX)

    def appearance(self, frame, mask):
        if not np.any(mask):
            return 0.
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        projection = cv2.calcBackProject([hsv], [0, 1], self.histogram, [0, 180, 0, 256], 1)
        return float(np.mean(projection[mask > 0] > 12))

    def search(self, frame):
        """Reject weak matches and distinct locations with almost equal evidence."""
        height, width = frame.shape[:2]
        factor = min(1., 480 / max(height, width))
        image = cv2.resize(frame, None, fx=factor, fy=factor) if factor < 1 else frame
        ih, iw = image.shape[:2]
        th, tw = self.template.shape[:2]
        # A target sliding behind an occluder shrinks its visible area without changing
        # scale; keep the estimate inside the searched range so it never yields a tiny
        # template that matches almost anywhere.
        scale_estimate = float(np.clip(np.sqrt(max(1, self.area) / self.initial_area), .4, 1.45))
        candidates = []
        best = None
        for scale in sorted(set([*np.linspace(.4, 1.45, 15), float(scale_estimate), 1.])):
            size = (max(5, round(tw * scale * factor)), max(5, round(th * scale * factor)))
            if size[0] > iw or size[1] > ih:
                continue
            template = cv2.resize(self.template, size)
            mask = cv2.resize(self.template_mask, size, interpolation=cv2.INTER_NEAREST)
            response = cv2.matchTemplate(image, template, cv2.TM_SQDIFF_NORMED, mask=mask)
            response = np.nan_to_num(response, nan=2., posinf=2., neginf=2.)
            minimum, _, (x, y), _ = cv2.minMaxLoc(response)
            candidate = (max(0., 1-float(minimum)), x, y, size, mask)
            candidates.append(candidate)
            if best is None or candidate[0] > best[0]:
                best = candidate
            response[max(0,y-size[1]//2):y+size[1]//2+1,
                     max(0,x-size[0]//2):x+size[0]//2+1] = 2
            second, _, (ox, oy), _ = cv2.minMaxLoc(response)
            candidates.append((max(0., 1-float(second)), ox, oy, size, mask))
        if best is None or best[0] < .90:
            return None, 0.
        score, x, y, size, mask = best
        for other, ox, oy, osize, _ in candidates:
            distance = np.hypot(ox+osize[0]/2-x-size[0]/2, oy+osize[1]/2-y-size[1]/2)
            if distance > max(size) and other > score-.015:
                return None, score
        found = np.zeros(image.shape[:2], np.uint8)
        found[y:y+size[1], x:x+size[0]] = mask
        if factor < 1:
            found = cv2.resize(found, (width, height), interpolation=cv2.INTER_NEAREST)
        if self.appearance(frame, found) < .60:
            return None, score
        return found, score
