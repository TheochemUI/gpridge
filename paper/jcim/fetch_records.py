#!/usr/bin/env python3
"""Fetch the figure records from the public Hugging Face dataset.

The tables, trajectories and HDF5 files behind the figures live in the
dataset TheochemUI/gpridge-paper at the pinned revision REVISION.
records/MANIFEST.sha256 lists each file with its SHA-256 digest. A file that
is present with the right digest is left alone; a missing or stale one is
downloaded and checked before it replaces anything. PROVENANCE.tsv,
SOURCE.txt and the periodic test inputs under periodic/inputs/ stay in the
repository.

    python paper/jcim/fetch_records.py
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
MANIFEST = RECORDS / "MANIFEST.sha256"
REPO_ID = "TheochemUI/gpridge-paper"
REVISION = "7757dc7a277d9ac8b24f2b1c72411d8ea72e0550"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/records"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(path: Path = MANIFEST) -> dict[str, str]:
    """Map each record path, relative to records/, to its SHA-256 digest."""
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            rows[name.strip()] = digest
    return rows


def ensure_records(records: Path = RECORDS, quiet: bool = False) -> list[str]:
    """Download every missing or stale record; return the fetched paths.

    Raises RuntimeError when a download fails or a digest does not match.
    """
    fetched = []
    for name, digest in manifest(records / "MANIFEST.sha256").items():
        dest = records / name
        if dest.is_file() and sha256(dest) == digest:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        handle, staged = tempfile.mkstemp(prefix=dest.name + ".", dir=dest.parent)
        os.close(handle)
        part = Path(staged)
        try:
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", part)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"could not fetch {name}: {exc}") from exc
        got = sha256(part)
        if got != digest:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name}: SHA-256 {got} does not match {digest}")
        part.replace(dest)
        fetched.append(name)
        if not quiet:
            print(f"fetched {name}")
    return fetched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, default=RECORDS)
    args = parser.parse_args()
    try:
        fetched = ensure_records(args.records)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    total = len(manifest(args.records / "MANIFEST.sha256"))
    print(f"{total} records match MANIFEST.sha256 ({len(fetched)} fetched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
