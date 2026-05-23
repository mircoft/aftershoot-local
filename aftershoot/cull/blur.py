import cv2
import numpy as np

from ..config import CullThresholds


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def score_blur(bgr: np.ndarray, thresholds: CullThresholds) -> tuple[bool, str, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    variance = laplacian_variance(gray)
    if variance < thresholds.blur_laplacian_min:
        return (
            False,
            f"rozmazane (Laplacian={variance:.1f} < {thresholds.blur_laplacian_min})",
            variance,
        )
    return True, "ostre", variance
