from dataclasses import dataclass, field
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


@dataclass
class CullThresholds:
    blur_laplacian_min: float = 80.0
    exposure_mean_min: float = 35.0
    exposure_mean_max: float = 220.0
    shadow_clip_ratio_max: float = 0.12
    highlight_clip_ratio_max: float = 0.12
    expression_bad_min: float = 0.45
    expression_surprise_grimace_min: float = 0.55


@dataclass
class PipelineConfig:
    input_dir: Path
    output_dir: Path
    lut_path: Path | None = None
    rejected_subdir: str = "rejected"
    jpg_quality: int = 92
    skip_faces: bool = False
    copy_rejected: bool = False
    thresholds: CullThresholds = field(default_factory=CullThresholds)
