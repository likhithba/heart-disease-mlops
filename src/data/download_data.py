"""Download the official UCI Heart Disease dataset into ``data/raw``.

Source: UCI Machine Learning Repository, dataset id 45 ("Heart Disease"),
https://archive.ics.uci.edu/dataset/45/heart+disease (licence CC BY 4.0).

The script downloads the official zip archive, records its SHA-256 checksum and
download time in ``data/raw/download_manifest.json`` and extracts the archive
next to it. Existing raw files are never overwritten unless ``--force`` is
given, so the original download stays preserved.

Usage::

    python -m src.data.download_data          # download if missing
    python -m src.data.download_data --force  # re-download
    # already downloaded manually (zip or extracted folder) from the UCI page:
    python -m src.data.download_data --from-local "C:/Users/me/Downloads/heart+disease.zip"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import requests

from src.config import (
    RAW_CLEVELAND_FILE,
    RAW_DIR,
    RAW_ZIP_NAME,
    UCI_DATASET_URL,
    UCI_LANDING_PAGE,
)

logger = logging.getLogger(__name__)

MANIFEST_NAME = "download_manifest.json"


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, timeout: int = 60) -> Path:
    """Stream ``url`` to ``destination`` and return the path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        tmp = destination.with_suffix(destination.suffix + ".part")
        with tmp.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=65536):
                fh.write(chunk)
        tmp.replace(destination)
    logger.info("Saved %s (%d bytes)", destination, destination.stat().st_size)
    return destination


def extract_zip(zip_path: Path, target_dir: Path) -> list[str]:
    """Extract ``zip_path`` into ``target_dir`` and return the member names."""
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            # Guard against path traversal in archive member names.
            resolved = (target_dir / member).resolve()
            if not str(resolved).startswith(str(target_dir.resolve())):
                raise ValueError(f"Unsafe path in archive: {member}")
        archive.extractall(target_dir)
        return archive.namelist()


def download_dataset(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download and extract the dataset; return the Cleveland data file path."""
    zip_path = raw_dir / RAW_ZIP_NAME
    cleveland = raw_dir / RAW_CLEVELAND_FILE.name
    if cleveland.exists() and not force:
        logger.info("Raw data already present at %s - skipping download", cleveland)
        return cleveland

    download_file(UCI_DATASET_URL, zip_path)
    members = extract_zip(zip_path, raw_dir)
    write_manifest(raw_dir, members, method="automated download (this script)", zip_path=zip_path)
    return cleveland


def import_local(source: Path, raw_dir: Path = RAW_DIR) -> Path:
    """Copy a manually downloaded UCI archive (zip or extracted folder) into ``raw_dir``.

    Used when the machine running the pipeline cannot reach the UCI website.
    The files are copied byte-for-byte and checksummed so provenance is kept.
    """
    source = Path(source)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if source.is_file() and source.suffix == ".zip":
        shutil.copy2(source, raw_dir / RAW_ZIP_NAME)
        members = extract_zip(raw_dir / RAW_ZIP_NAME, raw_dir)
        zip_path = raw_dir / RAW_ZIP_NAME
    elif source.is_dir():
        members = []
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            rel = path.relative_to(source)
            (raw_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, raw_dir / rel)
            members.append(rel.as_posix())
        zip_path = None
    else:
        raise ValueError(f"{source} is neither a .zip file nor a directory")
    cleveland = raw_dir / RAW_CLEVELAND_FILE.name
    if not cleveland.exists():
        raise FileNotFoundError(f"{RAW_CLEVELAND_FILE.name} not found in {source}")
    write_manifest(
        raw_dir,
        members,
        method=f"manual download from UCI page, imported from {source.name}",
        zip_path=zip_path,
    )
    return cleveland


def write_manifest(raw_dir: Path, members: list[str], method: str, zip_path: Path | None) -> dict:
    """Record provenance and checksums of the raw files."""
    cleveland = raw_dir / RAW_CLEVELAND_FILE.name
    manifest = {
        "source_page": UCI_LANDING_PAGE,
        "download_url": UCI_DATASET_URL,
        "acquisition_method": method,
        "recorded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "zip_sha256": sha256_of(zip_path) if zip_path else None,
        "cleveland_sha256": sha256_of(cleveland),
        "cleveland_bytes": cleveland.stat().st_size,
        "extracted_files": sorted(members),
        "licence": "CC BY 4.0",
        "citation": (
            "Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). "
            "Heart Disease [Dataset]. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C52P4X"
        ),
    }
    (raw_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    logger.info("Wrote manifest; %s sha256=%s", cleveland.name, manifest["cleveland_sha256"])
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument(
        "--from-local", type=Path, help="import a manually downloaded zip or extracted folder"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.from_local:
        path = import_local(args.from_local)
    else:
        path = download_dataset(force=args.force)
    logger.info("Cleveland data available at %s", path)


if __name__ == "__main__":
    main()
