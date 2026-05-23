import cv2
import numpy as np

from ..config import CullThresholds


def score_exposure(bgr: np.ndarray, thresholds: CullThresholds) -> tuple[bool, str, dict]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    total = gray.size
    shadow_clip = float((gray < 8).sum()) / total
    highlight_clip = float((gray > 247).sum()) / total

    stats = {
        "mean": mean,
        "shadow_clip": shadow_clip,
        "highlight_clip": highlight_clip,
    }

    reasons: list[str] = []
    if mean < thresholds.exposure_mean_min:
        reasons.append(f"podexponovane (mean={mean:.1f})")
    if mean > thresholds.exposure_mean_max:
        reasons.append(f"preexponovane (mean={mean:.1f})")
    if shadow_clip > thresholds.shadow_clip_ratio_max:
        reasons.append(f"tmave oblasti orezane ({shadow_clip:.1%})")
    if highlight_clip > thresholds.highlight_clip_ratio_max:
        reasons.append(f"svetle oblasti orezane ({highlight_clip:.1%})")

    if reasons:
        return False, "; ".join(reasons), stats
    return True, "exponovanie OK", stats
