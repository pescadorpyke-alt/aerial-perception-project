"""Download and extract VisDrone2019-DET splits.

Sources, tried in order with ``--source auto`` (the default):
1. ``drive``: the official Google Drive links from https://github.com/VisDrone/VisDrone-Dataset
   (checked 2026-12-07). Google Drive refuses popular files for up to 24 hours once a download
   quota is hit, which happened on 2026-12-07.
2. ``mirror``: the copies Ultralytics hosts in its GitHub ``assets`` release, which its own
   VisDrone dataset config downloads. On 2026-12-07 their byte sizes matched the files previously
   downloaded from Google Drive; the conversion counts are checked against the official copy too
   (DECISIONS.md D-011).

The data has no explicit license; see docs/LICENSING.md. It is downloaded for research use and
never committed to this repository.

    python scripts/download.py --splits train val --out data/raw
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

MIRROR_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/{dirname}.zip"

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


def from_drive(file_id: str, zip_path: Path) -> None:
    import gdown

    result = gdown.download(id=file_id, output=str(zip_path), quiet=False)
    if result is None:
        raise RuntimeError("gdown returned no file")


def from_mirror(dirname: str, zip_path: Path) -> None:
    import requests

    url = MIRROR_URL.format(dirname=dirname)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        expected = int(r.headers.get("content-length", 0))
        written = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                written += len(chunk)
    if expected and written != expected:
        raise RuntimeError(f"incomplete download: {written} of {expected} bytes")


def download_split(split: str, out: Path, source: str = "auto") -> dict:
    file_id, dirname, size = SPLITS[split]
    split_dir = out / dirname
    if (split_dir / "annotations").is_dir() and (split_dir / "images").is_dir():
        print(f"{split}: already extracted at {split_dir}")
        return {"split": split, "source": "existing"}
    zip_path = out / f"{dirname}.zip"
    order = ["drive", "mirror"] if source == "auto" else [source]
    used = None
    for name in order:
        try:
            print(f"{split}: downloading (~{size}) from {name}")
            if name == "drive":
                from_drive(file_id, zip_path)
            else:
                from_mirror(dirname, zip_path)
            used = name
            break
        except Exception as exc:  # gdown and requests raise several exception types
            print(f"{split}: {name} failed: {type(exc).__name__}: {str(exc).splitlines()[0]}")
            zip_path.unlink(missing_ok=True)
    if used is None:
        raise SystemExit(f"{split}: every source failed ({', '.join(order)})")
    zip_bytes = zip_path.stat().st_size
    safe_extract(zip_path, out)
    if not (split_dir / "annotations").is_dir():
        raise SystemExit(f"{split}: expected {split_dir}/annotations after extraction")
    zip_path.unlink()
    print(f"{split}: extracted to {split_dir} (source: {used})")
    return {"split": split, "source": used, "zip_bytes": zip_bytes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=["train", "val"])
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--source", choices=["auto", "drive", "mirror"], default="auto")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = [download_split(split, args.out, args.source) for split in args.splits]
    (args.out / "download_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records))


if __name__ == "__main__":
    main()
