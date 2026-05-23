from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image


def parse_cube(path: Path) -> tuple[np.ndarray, int]:
    """Parse a .cube 3D LUT file. Returns (lut_table Nx3 float 0-1, size)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    size = 33
    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith("LUT_3D_SIZE"):
            size = int(line.split()[-1])
            break

    values: list[list[float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith(("TITLE", "LUT_", "DOMAIN_")):
            continue
        if re.match(r"^[A-Za-z_]", line):
            continue
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            values.append([float(parts[0]), float(parts[1]), float(parts[2])])
        except ValueError:
            continue

    expected = size ** 3
    if len(values) < expected:
        raise ValueError(f"LUT {path} has {len(values)} entries, expected {expected} (size {size})")

    table = np.array(values[:expected], dtype=np.float32)
    return table, size


def apply_cube_lut_numpy(rgb: np.ndarray, table: np.ndarray, size: int) -> np.ndarray:
    """Pure-numpy trilinear LUT (no scipy dependency)."""
    h, w, _ = rgb.shape
    lut = table.reshape((size, size, size, 3))
    src = rgb.astype(np.float32) / 255.0
    scaled = src * (size - 1)

    r = scaled[..., 0]
    g = scaled[..., 1]
    b = scaled[..., 2]

    r0 = np.floor(r).astype(np.int32)
    g0 = np.floor(g).astype(np.int32)
    b0 = np.floor(b).astype(np.int32)
    r1 = np.minimum(r0 + 1, size - 1)
    g1 = np.minimum(g0 + 1, size - 1)
    b1 = np.minimum(b0 + 1, size - 1)

    fr = (r - r0)[..., np.newaxis]
    fg = (g - g0)[..., np.newaxis]
    fb = (b - b0)[..., np.newaxis]

    c000 = lut[r0, g0, b0]
    c001 = lut[r0, g0, b1]
    c010 = lut[r0, g1, b0]
    c011 = lut[r0, g1, b1]
    c100 = lut[r1, g0, b0]
    c101 = lut[r1, g0, b1]
    c110 = lut[r1, g1, b0]
    c111 = lut[r1, g1, b1]

    c00 = c000 * (1 - fb) + c001 * fb
    c01 = c010 * (1 - fb) + c011 * fb
    c10 = c100 * (1 - fb) + c101 * fb
    c11 = c110 * (1 - fb) + c111 * fb
    c0 = c00 * (1 - fg) + c01 * fg
    c1 = c10 * (1 - fg) + c11 * fg
    out = c0 * (1 - fr) + c1 * fr
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def load_lut(path: Path | None) -> tuple[np.ndarray, int] | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"LUT file not found: {path}")
    table, size = parse_cube(path)
    return table, size


def apply_lut_to_bgr(bgr: np.ndarray, lut_data: tuple[np.ndarray, int] | None) -> np.ndarray:
    if lut_data is None:
        return bgr
    rgb = bgr[:, :, ::-1]
    table, size = lut_data
    out_rgb = apply_cube_lut_numpy(rgb, table, size)
    return out_rgb[:, :, ::-1]


def save_jpg(bgr: np.ndarray, dest: Path, quality: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgb = bgr[:, :, ::-1]
    Image.fromarray(rgb).save(dest, format="JPEG", quality=quality, optimize=True)
