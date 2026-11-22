#!/usr/bin/env python3
"""Check that meson.build installs every header the public API needs.

``include/gpr_optim/*.h`` are forwarding shims: each one includes a header
under ``gpr/``, ``backend/``, ``structures/`` or ``managers/``, which in turn
includes more. ``install_subdir`` ships only the shims, so every header in
their transitive closure has to appear in the ``_impl_headers`` dict as well
or ``#include <gpr_optim/X.h>`` fails to resolve against an installed prefix.

Nothing in the build compiles the shims, so a missing entry is invisible until
a downstream consumer tries to use the installed package.

Usage::

    python3 scripts/check_install_closure.py           # check, exit 1 on drift
    python3 scripts/check_install_closure.py --print    # emit the correct dict
"""

from __future__ import annotations

import argparse
import ast
import collections
import glob
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEARCH = [".", "include"]
INCLUDE_RE = re.compile(r'#include\s+"([^"]+)"')
INSTALL_SHIMS_RE = re.compile(
    r"\binstall_subdir\s*\(\s*['\"]include/gpr_optim['\"]"
)


def resolve(inc: str, includer_dir: str) -> str | None:
    """Resolve a quoted include the way the compiler does: includer dir first,
    then each -I root."""
    for base in [includer_dir] + SEARCH:
        candidate = os.path.normpath(os.path.join(base, inc))
        if os.path.isfile(candidate):
            return candidate
    return None


def closure() -> set[str]:
    """Every in-repo header reachable from the public shims.

    ``gpr/neb/GPNEB.h`` is a root of its own: the public shim includes it,
    and an install that ships the shim without this header does not compile.
    """
    seen: set[str] = set()
    stack = sorted(glob.glob("include/gpr_optim/*.h"))
    if os.path.isfile("gpr/neb/GPNEB.h"):
        stack.append("gpr/neb/GPNEB.h")
    while stack:
        path = stack.pop()
        if path in seen:
            continue
        seen.add(path)
        directory = os.path.dirname(path)
        with open(path, errors="ignore") as handle:
            text = handle.read()
        for inc in INCLUDE_RE.findall(text):
            target = resolve(inc, directory)
            if target and target not in seen:
                stack.append(target)
    return {p for p in seen if not p.startswith("include/gpr_optim/")}


def broken_shims() -> list[str]:
    """Forwarding headers under include/gpr_optim whose quoted includes fail to resolve."""
    broken: list[str] = []
    for path in sorted(glob.glob("include/gpr_optim/*.h")):
        directory = os.path.dirname(path)
        with open(path, errors="ignore") as handle:
            text = handle.read()
        includes = INCLUDE_RE.findall(text)
        if not includes:
            broken.append(f"{path} (no quoted #include target)")
            continue
        for inc in includes:
            if resolve(inc, directory) is None:
                broken.append(f"{path} -> {inc}")
    return broken


def shims_installed(text: str | None = None) -> bool:
    """Whether meson.build installs the include/gpr_optim forwarding directory."""
    if text is None:
        with open("meson.build") as handle:
            text = handle.read()
    uncommented = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    return INSTALL_SHIMS_RE.search(uncommented) is not None


def installed() -> set[str]:
    """The header paths meson.build currently installs."""
    with open("meson.build") as handle:
        text = handle.read()
    start = text.index("_impl_headers = {")
    end = text.index("}", text.index("],", start))
    body = text[start + len("_impl_headers = ") : end + 1]
    # The dict is a plain literal of str -> [str]; ast handles it directly.
    mapping = ast.literal_eval(body)
    return {
        f"{subdir}/{header}"
        for subdir, headers in mapping.items()
        for header in headers
    }


def render(paths: set[str]) -> str:
    grouped: dict[str, list[str]] = collections.defaultdict(list)
    for path in sorted(paths):
        grouped[os.path.dirname(path)].append(os.path.basename(path))
    lines = []
    for subdir in sorted(grouped):
        lines.append(f"        '{subdir}': [")
        for header in sorted(grouped[subdir]):
            lines.append(f"            '{header}',")
        lines.append("        ],")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print",
        dest="emit",
        action="store_true",
        help="print the correct _impl_headers body instead of checking",
    )
    args = parser.parse_args()

    os.chdir(REPO)
    required = closure()
    shipped = installed()

    if args.emit:
        print(render(required | {p for p in shipped if os.path.isfile(p)}))
        return 0

    if not shims_installed():
        print(
            "meson.build does not install_subdir('include/gpr_optim', ...).",
            file=sys.stderr,
        )
        return 1

    bad_shims = broken_shims()
    if bad_shims:
        print(
            "Forwarding headers under include/gpr_optim have unresolved targets:",
            file=sys.stderr,
        )
        for item in bad_shims:
            print(f"  {item}", file=sys.stderr)
        return 1

    missing = sorted(required - shipped)
    if missing:
        print(
            "meson.build does not install every header the public API needs.\n"
            "An installed <gpr_optim/...> include will fail to resolve on:",
            file=sys.stderr,
        )
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        print(
            "\nRegenerate with: python3 scripts/check_install_closure.py --print",
            file=sys.stderr,
        )
        return 1

    stale = sorted(p for p in shipped if not os.path.isfile(p))
    if stale:
        print("meson.build installs headers that do not exist:", file=sys.stderr)
        for path in stale:
            print(f"  {path}", file=sys.stderr)
        return 1

    print(f"install closure OK: {len(required)} headers reachable, all shipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
