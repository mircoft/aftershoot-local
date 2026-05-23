#!/usr/bin/env python3
"""Aftershoot2 CLI — local photo culling, LUT, JPG export."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from aftershoot.config import CullThresholds, PipelineConfig
from aftershoot.pipeline import run_pipeline


def _configure_gpu() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        if gpus:
            logging.info("TensorFlow GPU: %s", [g.name for g in gpus])
        else:
            logging.info(
                "TensorFlow bezi na CPU (na Windows je GPU casto nedostupne; blur/exposure su aj tak rychle)"
            )
    except Exception as exc:
        logging.debug("TensorFlow GPU setup skipped: %s", exc)


def _default_lut() -> Path | None:
    repo = Path(__file__).resolve().parent
    presets = repo / "presets"
    if not presets.is_dir():
        return None
    cubes = sorted(presets.glob("*.cube"))
    return cubes[0] if cubes else None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Aftershoot2 — AI vyber fotiek, LUT a export JPG (lokalne, Windows + NVIDIA)"
    )
    p.add_argument("--input", "-i", type=Path, required=True, help="Priečinok so vstupnými fotkami")
    p.add_argument("--output", "-o", type=Path, required=True, help="Priečinok pre výstup")
    p.add_argument("--lut", "-l", type=Path, default=None, help="Cesta k .cube LUT (voliteľné)")
    p.add_argument(
        "--copy-rejected",
        action="store_true",
        help="Zlé fotky kopírovať do rejected/ namiesto presunu",
    )
    p.add_argument("--skip-faces", action="store_true", help="Preskočiť analýzu výrazu tváre")
    p.add_argument("--jpg-quality", type=int, default=92, help="Kvalita JPG exportu (1-100)")
    p.add_argument("--blur-min", type=float, default=80.0, help="Min. Laplacian variance (ostrosť)")
    p.add_argument("-v", "--verbose", action="store_true", help="Podrobnejšie logy")
    return p


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    _configure_gpu()

    lut_path = args.lut
    if lut_path is None:
        lut_path = _default_lut()
        if lut_path:
            logging.info("Pouzivam predvoleny LUT: %s", lut_path)

    thresholds = CullThresholds(blur_laplacian_min=args.blur_min)
    config = PipelineConfig(
        input_dir=args.input.resolve(),
        output_dir=args.output.resolve(),
        lut_path=lut_path.resolve() if lut_path else None,
        jpg_quality=args.jpg_quality,
        skip_faces=args.skip_faces,
        copy_rejected=args.copy_rejected,
        thresholds=thresholds,
    )

    summary = run_pipeline(config)
    print(
        f"\nHotovo: {summary['accepted']} prijatych, "
        f"{summary['rejected']} zamietnutych z {summary['total']} fotiek."
    )
    print(f"Report: {config.output_dir / 'report.json'}")
    print(f"Vystup JPG: {config.output_dir / 'selected'}")
    if summary["rejected"]:
        print(f"Zamietnute: {config.output_dir / config.rejected_subdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
