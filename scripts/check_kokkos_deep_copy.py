"""Refuse a Kokkos copy in the library that bypasses audited_deep_copy.

kokkosTransferAuditStats counts only the copies made through
gpr/linalg/KokkosAuditedCopy.h. A raw Kokkos::deep_copy, an unqualified
deep_copy found by argument-dependent lookup, or
create_mirror_view_and_copy anywhere else in gpr/ moves data the transfer
pins never see, so they would read zero for a copy that happened.

Pass the source root, or a directory or file to scan instead of gpr/.
Prints every bypass and exits 1 if there is one. With --expect N it exits 0
only when it finds exactly N, which tests the checker on a known input.
"""

import argparse
import re
import sys
from pathlib import Path

ALLOWED = Path("gpr/linalg/KokkosAuditedCopy.h")
SUFFIXES = {".h", ".hpp", ".cpp", ".cc", ".cu", ".inl"}
BYPASS = re.compile(
    r"(?<![\w:])(?:Kokkos\s*::\s*)?"
    r"(?:deep_copy|create_mirror_view_and_copy)\s*\("
)
LINE_COMMENT = re.compile(r"//.*")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def strip_comments(text: str) -> str:
    # Keep the newlines of block comments so line numbers stay true.
    text = BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return "\n".join(LINE_COMMENT.sub("", line) for line in text.split("\n"))


def bypasses(path: Path, shown: Path) -> list[str]:
    found = []
    code = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
    for number, line in enumerate(code.split("\n"), start=1):
        if BYPASS.search(line):
            found.append(f"{shown}:{number}: {line.strip()}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="source root")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="files or directories under root (default: gpr)",
    )
    parser.add_argument(
        "--expect",
        type=int,
        help="exit 0 only if exactly this many bypasses are found",
    )
    args = parser.parse_intermixed_args()
    root = args.root.resolve()
    targets = args.paths or [Path("gpr")]
    files = []
    for target in targets:
        full = target if target.is_absolute() else root / target
        if full.is_dir():
            files.extend(p for p in sorted(full.rglob("*")) if p.suffix in SUFFIXES)
        elif full.is_file():
            files.append(full)
        else:
            print(f"{target}: no such file or directory", file=sys.stderr)
            return 2
    found = []
    for path in files:
        try:
            shown = path.resolve().relative_to(root)
        except ValueError:
            shown = path
        if shown == ALLOWED:
            continue
        found.extend(bypasses(path, shown))
    for line in found:
        print(line)
    if args.expect is not None:
        if len(found) == args.expect:
            return 0
        print(
            f"found {len(found)} bypasses, expected {args.expect}",
            file=sys.stderr,
        )
        return 1
    if found:
        print(
            f"{len(found)} Kokkos copies bypass audited_deep_copy "
            f"({ALLOWED})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
