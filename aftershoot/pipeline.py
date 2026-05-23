from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .config import PipelineConfig
from .cull import score_blur, score_exposure, score_expression
from .ingest import discover_images
from .lut import apply_lut_to_bgr, load_lut, save_jpg

logger = logging.getLogger(__name__)


@dataclass
class PhotoResult:
    path: Path
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def _read_image(path: Path) -> tuple[np.ndarray | None, str | None]:
    data = path.read_bytes()
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return None, "subor sa nepodarilo nacitat"
    return arr, None


def evaluate_photo(bgr, config: PipelineConfig) -> PhotoResult:
    t = config.thresholds
    reasons: list[str] = []
    metrics: dict = {}

    ok_blur, blur_msg, blur_val = score_blur(bgr, t)
    metrics["blur"] = {"ok": ok_blur, "detail": blur_msg, "laplacian": blur_val}
    if not ok_blur:
        reasons.append(blur_msg)

    ok_exp, exp_msg, exp_stats = score_exposure(bgr, t)
    metrics["exposure"] = {"ok": ok_exp, "detail": exp_msg, **exp_stats}
    if not ok_exp:
        reasons.append(exp_msg)

    ok_expr, expr_msg, expr_detail = score_expression(
        bgr, t, skip=config.skip_faces
    )
    metrics["expression"] = {"ok": ok_expr, "detail": expr_msg, "raw": expr_detail}
    if not ok_expr:
        reasons.append(expr_msg)

    return PhotoResult(
        path=Path("."),
        accepted=len(reasons) == 0,
        reasons=reasons,
        metrics=metrics,
    )


def run_pipeline(config: PipelineConfig) -> dict:
    images = discover_images(config.input_dir)
    if not images:
        logger.warning("No images found in %s", config.input_dir)

    lut_data = load_lut(config.lut_path)
    output_good = config.output_dir / "selected"
    output_rejected = config.output_dir / config.rejected_subdir
    output_good.mkdir(parents=True, exist_ok=True)
    output_rejected.mkdir(parents=True, exist_ok=True)

    report: list[dict] = []
    accepted_count = 0
    rejected_count = 0

    for path in tqdm(images, desc="Spracovanie fotiek", unit="foto"):
        bgr, err = _read_image(path)
        result = PhotoResult(path=path, accepted=False, reasons=[err] if err else [])
        if bgr is None:
            rejected_count += 1
            report.append(_result_to_dict(result))
            continue

        evaluated = evaluate_photo(bgr, config)
        evaluated.path = path
        result = evaluated

        rel_name = path.name
        if result.accepted:
            accepted_count += 1
            processed = apply_lut_to_bgr(bgr, lut_data)
            dest = output_good / f"{path.stem}.jpg"
            save_jpg(processed, dest, config.jpg_quality)
        else:
            rejected_count += 1
            dest = output_rejected / rel_name
            if config.copy_rejected:
                shutil.copy2(path, dest)
            else:
                try:
                    shutil.move(str(path), str(dest))
                except shutil.Error:
                    shutil.copy2(path, dest)

        report.append(_result_to_dict(result))

    summary = {
        "input": str(config.input_dir),
        "output": str(config.output_dir),
        "lut": str(config.lut_path) if config.lut_path else None,
        "total": len(images),
        "accepted": accepted_count,
        "rejected": rejected_count,
        "photos": report,
    }

    report_path = config.output_dir / "report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _result_to_dict(result: PhotoResult) -> dict:
    return {
        "path": str(result.path),
        "accepted": result.accepted,
        "reasons": result.reasons,
        "metrics": result.metrics,
    }
