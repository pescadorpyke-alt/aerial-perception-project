"""Download and extract VisDrone2019-DET splits from the official Google Drive links.

Links and file IDs are copied from https://github.com/VisDrone/VisDrone-Dataset (checked 2026-12-07).
The data has no explicit license; see docs/LICENSING.md. It is downloaded for research use and
never committed to this repository.

    python scripts/download.py --splits train val --out data/raw
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

# split name -> (Google Drive file ID, extracted directory name, size stated in the VisDrone README)
SPLITS = {
    "train": ("1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn", "VisDrone2019-DET-train", "1.44 GB"),
    "val": ("1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59", "VisDrone2019-DET-val", "0.07 GB"),
    "test-dev": ("1PFdW_VFSCfZ_sTSZAGjQdifF_Xd5mf0V", "VisDrone2019-DET-test-dev", "0.28 GB"),
}


def safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract a zip, refusing entries that would land outside ``dest``."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise RuntimeError(f"unsafe path in archive: {member.filename}")
        zf.extractall(dest)


def download_split(split: str, out: Path) -> Path:
    import gdown

    file_id, dirname, size = SPLITS[split]
    split_dir = out / dirname
    if (split_dir / "annotations").is_dir() and (split_dir / "images").is_dir():
        print(f"{split}: already extracted at {split_dir}")
        return split_dir
    zip_path = out / f"{dirname}.zip"
    if not zip_path.exists():
        print(f"{split}: downloading {size} from Google Drive id {file_id}")
        result = gdown.download(id=file_id, output=str(zip_path), quiet=False)
        if result is None:
            raise SystemExit(
                f"download failed for {split}. Google Drive may be rate-limiting; "
                "retry later or download manually from the VisDrone README."
            )
    safe_extract(zip_path, out)
    if not (split_dir / "annotations").is_dir():
        raise SystemExit(f"{split}: expected {split_dir}/annotations after extraction")
    zip_path.unlink()
    print(f"{split}: extracted to {split_dir}")
    return split_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=["train", "val"])
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        download_split(split, args.out)


if __name__ == "__main__":
    main()
