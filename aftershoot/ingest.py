from pathlib import Path

from .config import IMAGE_EXTENSIONS


def discover_images(folder: Path) -> list[Path]:
    folder = folder.resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"Input folder does not exist: {folder}")

    files: list[Path] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.parent.name == "rejected":
            continue
        files.append(path)
    return files
