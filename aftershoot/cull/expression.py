from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..config import CullThresholds

if TYPE_CHECKING:
    from fer import FER

logger = logging.getLogger(__name__)

BAD_EMOTIONS = frozenset({"angry", "disgust", "fear"})
ALLOWED_EMOTIONS = frozenset({"happy", "sad", "neutral"})

_fer_detector: FER | None = None


def _get_detector() -> FER:
    global _fer_detector
    if _fer_detector is None:
        from fer import FER

        _fer_detector = FER(mtcnn=True)
    return _fer_detector


def _dominant_emotion(emotions: dict[str, float]) -> tuple[str, float]:
    if not emotions:
        return "neutral", 0.0
    label = max(emotions, key=emotions.get)
    return label, float(emotions[label])


def _is_bad_expression(label: str, score: float, emotions: dict[str, float], thresholds: CullThresholds) -> tuple[bool, str]:
    if label in BAD_EMOTIONS and score >= thresholds.expression_bad_min:
        return True, f"vyraz tvari ({label}={score:.2f})"

    if label == "surprise" and score >= thresholds.expression_surprise_grimace_min:
        happy = float(emotions.get("happy", 0.0))
        if happy < 0.25:
            return True, f"grimasa / prekvapenie (surprise={score:.2f})"

    if label in ALLOWED_EMOTIONS:
        return False, f"vyraz OK ({label}={score:.2f})"

    if label == "surprise":
        return False, f"prekvapenie tolerovane (surprise={score:.2f})"

    return False, f"vyraz OK ({label}={score:.2f})"


def score_expression(
    bgr: np.ndarray,
    thresholds: CullThresholds,
    *,
    skip: bool = False,
) -> tuple[bool, str, dict | None]:
    if skip:
        return True, "vyraz preskoceny", None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    try:
        detector = _get_detector()
        results = detector.detect_emotions(rgb)
    except Exception as exc:
        logger.warning("Expression detection failed: %s", exc)
        return True, "vyraz nedetekovany (chyba modelu)", None

    if not results:
        return True, "bez tvare", None

    worst_label = "neutral"
    worst_score = 0.0
    worst_emotions: dict[str, float] = {}
    detail: list[dict] = []

    for face in results:
        emotions = face.get("emotions") or {}
        label, score = _dominant_emotion(emotions)
        bad, reason = _is_bad_expression(label, score, emotions, thresholds)
        detail.append({"label": label, "score": score, "bad": bad, "reason": reason})
        if bad and score > worst_score:
            worst_label = label
            worst_score = score
            worst_emotions = emotions

    for entry in detail:
        if entry["bad"]:
            return False, entry["reason"], {"faces": detail, "emotions": worst_emotions}

    best = max(detail, key=lambda d: d["score"])
    return True, best["reason"], {"faces": detail}
