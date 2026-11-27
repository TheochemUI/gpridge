#!/usr/bin/env python3
"""Check distribution metadata against the stable source tag before upload."""

from __future__ import annotations

import argparse
import email
import re
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


def distribution_metadata(path: Path) -> email.message.Message:
    if path.name.endswith(".whl"):
        with zipfile.ZipFile(path) as archive:
            names = [
                name
                for name in archive.namelist()
                if len(PurePosixPath(name).parts) == 2
                and PurePosixPath(name).parts[0].endswith(".dist-info")
                and PurePosixPath(name).name == "METADATA"
            ]
            if len(names) != 1:
                raise ValueError(f"{path.name}: expected one wheel metadata record")
            payload = archive.read(names[0])
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            members = [
                member
                for member in archive.getmembers()
                if member.isfile()
                and len(PurePosixPath(member.name).parts) == 2
                and PurePosixPath(member.name).name == "PKG-INFO"
            ]
            if len(members) != 1:
                raise ValueError(f"{path.name}: expected one source metadata record")
            stream = archive.extractfile(members[0])
            assert stream is not None
            payload = stream.read()
    else:
        raise ValueError(f"{path.name}: unsupported distribution format")
    return email.message_from_bytes(payload)


def check_artifacts(reference: str, paths: list[Path]) -> str:
    tag = re.fullmatch(r"refs/tags/v([0-9]+\.[0-9]+\.[0-9]+)", reference)
    if tag is None:
        raise ValueError("publication requires a stable vMAJOR.MINOR.PATCH tag")
    if not paths:
        raise ValueError("no distributions to publish")
    version = tag[1]
    for path in paths:
        metadata = distribution_metadata(path)
        names = metadata.get_all("Name", [])
        versions = metadata.get_all("Version", [])
        if len(names) != 1 or re.sub(r"[-_.]+", "-", names[0]).lower() != "gpr-optim":
            raise ValueError(f"{path.name}: expected the gpr_optim distribution")
        if versions != [version]:
            raise ValueError(
                f"{path.name}: versions {versions!r} disagree with tag {version}"
            )
    return version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    paths = sorted(args.directory.glob("*.whl")) + sorted(
        args.directory.glob("*.tar.gz")
    )
    try:
        version = check_artifacts(args.ref, paths)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    print(f"{len(paths)} distributions match stable tag v{version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
