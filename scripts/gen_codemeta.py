#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Generate or check codemeta.json at the repository root from CITATION.cff via cffconvert.

cffconvert does not map preferred-citation, so the script adds it as the
codemeta referencePublication.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CITATION = ROOT / "CITATION.cff"
CODEMETA = ROOT / "codemeta.json"


def reference_publication() -> dict | None:
    """Map the preferred-citation of CITATION.cff to a schema.org ScholarlyArticle."""
    import yaml

    cff = yaml.safe_load(CITATION.read_text(encoding="utf-8"))
    cited = cff.get("preferred-citation")
    if not cited:
        return None
    authors = []
    for person in cited.get("authors", []):
        entry = {
            "@type": "Person",
            "familyName": person["family-names"],
            "givenName": person["given-names"],
        }
        if "orcid" in person:
            entry["@id"] = person["orcid"]
        authors.append(entry)
    article = {"@type": "ScholarlyArticle", "author": authors, "name": cited["title"]}
    if "doi" in cited:
        article["@id"] = f"https://doi.org/{cited['doi']}"
        article["identifier"] = f"https://doi.org/{cited['doi']}"
    if "url" in cited:
        article["url"] = cited["url"]
    if "date-published" in cited:
        article["datePublished"] = str(cited["date-published"])
    if "journal" in cited:
        article["isPartOf"] = {"@type": "Periodical", "name": cited["journal"]}
    return article


def expected_codemeta() -> str:
    proc = subprocess.run(
        ["cffconvert", "-f", "codemeta", "-i", str(CITATION)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    publication = reference_publication()
    if publication is not None:
        data["referencePublication"] = publication
    return json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--write", action="store_true", help="write codemeta.json from CITATION.cff"
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="fail when codemeta.json differs from CITATION.cff",
    )
    args = parser.parse_args()

    rendered = expected_codemeta()
    if args.write:
        CODEMETA.write_text(rendered, encoding="utf-8")
        print(f"wrote {CODEMETA.relative_to(ROOT)} from {CITATION.relative_to(ROOT)}")
        return 0

    if not CODEMETA.is_file():
        print(
            "codemeta.json is missing; run 'pixi run -e docs python scripts/gen_codemeta.py --write'",
            file=sys.stderr,
        )
        return 1

    current = CODEMETA.read_text(encoding="utf-8")
    if current != rendered:
        print(
            "codemeta.json differs from CITATION.cff; run 'pixi run -e docs python scripts/gen_codemeta.py --write'",
            file=sys.stderr,
        )
        return 1

    print("codemeta.json matches CITATION.cff")
    return 0


if __name__ == "__main__":
    sys.exit(main())
