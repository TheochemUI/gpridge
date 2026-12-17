#!/usr/bin/env python3
"""Check OpenMP and libquadmath link flags in a configured meson build.

Reads ``meson introspect --targets`` and ``build.ninja``. The two views must
agree. When OpenMP is off, no target outside the rgpot subproject may carry
``-fopenmp`` on its link line. When OpenMP is on, the libraries and drivers
that link the project OpenMP dependency must carry it. libquadmath, when the
caller passes an explicit user list, is required on that list and forbidden
everywhere else, including the four targets that used to match by name.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

# libquadmath entry points. __float128 arithmetic is a compiler builtin and
# is intentionally not in this pattern.
QUADMATH_API = re.compile(
    r"""#\s*include\s*[<"]quadmath\.h[>"]"""
    r"|\b(?:fabsq|sqrtq|strtoflt128|quadmath_snprintf|copysignq|fmaq)\b"
)

OPENMP_EXPECTED = (
    "gpridge",
    "gpr_scheme2_product",
    "gpr_engine",
    "gprd",
    "gprn",
)
# These four used to receive -lquadmath from a name comparison. None of them
# calls libquadmath. They must stay off the explicit user list.
QUADMATH_FORBIDDEN = (
    "test_training_product",
    "test_ozaki_scheme",
    "test_ozaki_scheme_ii",
    "bench_training_product",
)


def _fail(messages: list[str]) -> int:
    for message in messages:
        print(message, file=sys.stderr)
    return 1


def _is_openmp_flag(arg: str) -> bool:
    return arg == "-fopenmp" or arg.startswith("-fopenmp=")


def _is_quadmath_flag(arg: str) -> bool:
    return arg == "-lquadmath"


def _run_introspect(meson: str, builddir: Path) -> list[dict]:
    proc = subprocess.run(
        [meson, "introspect", "--targets", str(builddir)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"meson introspect --targets failed: {detail}")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"meson introspect --targets returned invalid JSON: {exc}"
        ) from exc
    if not isinstance(payload, list):
        raise RuntimeError("meson introspect --targets did not return a list")
    return payload


def _link_parameters(target: dict) -> list[str]:
    parameters: list[str] = []
    for source in target.get("target_sources") or []:
        if "linker" not in source:
            continue
        values = source.get("parameters") or []
        if not isinstance(values, list) or any(
            not isinstance(item, str) for item in values
        ):
            raise RuntimeError(
                f"target {target.get('name')!r} has a non-list linker parameter block"
            )
        parameters.extend(values)
    return parameters


def _relative_output(builddir: Path, filename: str) -> str:
    path = Path(filename)
    try:
        return path.resolve().relative_to(builddir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _parse_ninja_link_args(builddir: Path) -> dict[str, list[str]]:
    ninja = builddir / "build.ninja"
    if not ninja.is_file():
        raise RuntimeError(f"missing {ninja}")
    edges: dict[str, list[str]] = {}
    output = ""
    pending: list[str] = []
    in_link = False

    def _commit() -> None:
        nonlocal in_link
        if output and pending:
            text = "".join(pending)
            try:
                args = shlex.split(text, posix=True)
            except ValueError as exc:
                raise RuntimeError(
                    f"cannot parse LINK_ARGS for {output}: {exc}"
                ) from exc
            raw_has = _raw_has_flag(text, "-fopenmp")
            token_has = any(_is_openmp_flag(arg) for arg in args)
            if raw_has != token_has:
                raise RuntimeError(
                    f"LINK_ARGS parser disagrees with a raw -fopenmp scan for {output}"
                )
            edges[output] = args
        pending.clear()
        in_link = False

    for line in ninja.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("build "):
            _commit()
            output = line[len("build ") :].split(":", 1)[0].strip()
            continue
        if output and line.startswith(" LINK_ARGS ="):
            _commit()
            in_link = True
            pending.append(line.split("=", 1)[1].lstrip())
            continue
        if in_link and line.endswith("\\"):
            # ninja line continuation is not expected from meson, and a silent
            # join would hide a flag. Refuse it.
            raise RuntimeError(f"continued LINK_ARGS line for {output} is not accepted")
        if (
            in_link
            and (line.startswith(" ") or line.startswith("\t"))
            and "=" not in line.split()[0:1]
        ):
            pending.append(" " + line.strip())
            continue
        if in_link:
            _commit()
    _commit()
    return edges


def _raw_has_flag(text: str, flag: str) -> bool:
    padded = f" {text} "
    return f" {flag} " in padded or f" {flag}=" in padded or f"'{flag}'" in text


def _names_with_flag(targets: list[dict], predicate) -> list[str]:
    found = []
    for target in targets:
        if predicate(_link_parameters(target)):
            sub = target.get("subproject") or ""
            label = target.get("name") or target.get("id") or "?"
            found.append(f"{sub}:{label}" if sub else str(label))
    return found


def _preview(names: list[str], limit: int = 12) -> str:
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f", and {len(names) - limit} more"


KOKKOS_OPENMP_EXPECTED = (
    "gpridge",
    "gpr_engine",
    "gprd",
    "gprn",
)


def check_openmp(
    targets: list[dict],
    ninja_edges: dict[str, list[str]],
    enabled: bool,
    builddir: Path,
    kokkos_openmp: bool = False,
) -> list[str]:
    errors: list[str] = []
    intro_by_output: dict[str, bool] = {}
    for target in targets:
        has = any(_is_openmp_flag(arg) for arg in _link_parameters(target))
        for filename in target.get("filename") or []:
            intro_by_output[_relative_output(builddir, filename)] = has

    mismatched = []
    for output, args in ninja_edges.items():
        ninja_has = any(_is_openmp_flag(arg) for arg in args)
        if output not in intro_by_output:
            continue
        if intro_by_output[output] != ninja_has:
            mismatched.append(output)
    if mismatched:
        errors.append(
            "introspect and build.ninja disagree on -fopenmp for "
            + _preview(mismatched)
        )

    non_rgpot = []
    for target in targets:
        if target.get("subproject") == "rgpot":
            continue
        if any(_is_openmp_flag(arg) for arg in _link_parameters(target)):
            non_rgpot.append(target.get("name") or target.get("id") or "?")

    by_name = {target.get("name"): target for target in targets}
    if enabled or kokkos_openmp:
        expected_targets = OPENMP_EXPECTED if enabled else KOKKOS_OPENMP_EXPECTED
        missing = []
        for name in expected_targets:
            target = by_name.get(name)
            if target is None:
                missing.append(f"{name} (target absent)")
                continue
            if not any(_is_openmp_flag(arg) for arg in _link_parameters(target)):
                missing.append(name)
        core = [
            target
            for target in targets
            if str(target.get("name") or "").startswith("_core.")
            and target.get("subproject") in (None, "")
        ]
        if (
            enabled
            and core
            and not any(
                any(_is_openmp_flag(arg) for arg in _link_parameters(target))
                for target in core
            )
        ):
            missing.append("_core")
        if missing:
            reason = "use_openmp" if enabled else "Kokkos OpenMP"
            errors.append(
                f"{reason} is on but these link lines have no -fopenmp: "
                + ", ".join(missing)
            )
    else:
        if non_rgpot:
            errors.append(
                f"-fopenmp is on {len(non_rgpot)} non-rgpot link lines "
                f"with use_openmp off: {_preview(non_rgpot)}"
            )
        rgpot_compiled_with_openmp = False
        for target in targets:
            if target.get("subproject") != "rgpot":
                continue
            for source in target.get("target_sources") or []:
                if "linker" in source:
                    continue
                if any(
                    _is_openmp_flag(arg) for arg in (source.get("parameters") or [])
                ):
                    rgpot_compiled_with_openmp = True
        umbrella = [
            target
            for target in targets
            if target.get("subproject") == "rgpot" and target.get("name") == "rgpot"
        ]
        if rgpot_compiled_with_openmp and (
            not umbrella
            or not any(
                any(_is_openmp_flag(arg) for arg in _link_parameters(target))
                for target in umbrella
            )
        ):
            errors.append(
                "rgpot objects are compiled with -fopenmp but librgpot does not "
                "link it. The cell-walk runtime has to stay on the umbrella "
                "library; only the consumer edge is removed."
            )
        ninja_non_rgpot = [
            output
            for output, args in ninja_edges.items()
            if not output.startswith("subprojects/rgpot/")
            and any(_is_openmp_flag(arg) for arg in args)
        ]
        if ninja_non_rgpot:
            errors.append(
                f"build.ninja still has -fopenmp on {len(ninja_non_rgpot)} "
                f"non-rgpot LINK_ARGS: {_preview(ninja_non_rgpot)}"
            )
    return errors


def _quadmath_sources(target: dict, source_root: Path) -> list[str]:
    root = source_root.resolve()
    hits: list[str] = []
    for block in target.get("target_sources") or []:
        for name in block.get("sources") or []:
            path = Path(name)
            try:
                relative = path.resolve().relative_to(root)
            except ValueError:
                continue
            if not relative.parts or relative.parts[0] == "subprojects":
                continue
            if not path.is_file():
                raise RuntimeError(
                    f"missing source listed for {target.get('name')}: {path}"
                )
            text = path.read_text(encoding="utf-8", errors="replace")
            if QUADMATH_API.search(text):
                hits.append(relative.as_posix())
    return hits


def check_quadmath(
    targets: list[dict], users: list[str], source_root: Path
) -> list[str]:
    errors: list[str] = []
    user_set = set(users)
    api_users: set[str] = set()
    for target in targets:
        name = str(target.get("name") or "")
        if _quadmath_sources(target, source_root):
            api_users.add(name)
    missing_from_list = sorted(api_users - user_set)
    listed_without_api = sorted(user_set - api_users)
    if missing_from_list:
        errors.append(
            "sources call libquadmath but the explicit user list omits: "
            + ", ".join(missing_from_list)
        )
    if listed_without_api:
        errors.append(
            "explicit quadmath users do not call libquadmath: "
            + ", ".join(listed_without_api)
        )
    overlap = sorted(user_set.intersection(QUADMATH_FORBIDDEN))
    if overlap:
        errors.append("explicit quadmath users must not include " + ", ".join(overlap))
    linked = []
    by_name: dict[str, list[dict]] = {}
    for target in targets:
        name = str(target.get("name") or "")
        by_name.setdefault(name, []).append(target)
        if any(_is_quadmath_flag(arg) for arg in _link_parameters(target)):
            linked.append(name)
    linked_set = set(linked)
    missing = sorted(user_set - linked_set)
    extra = sorted(linked_set - user_set)
    forbidden_hit = sorted(linked_set.intersection(QUADMATH_FORBIDDEN))
    if missing:
        errors.append("quadmath users missing -lquadmath: " + ", ".join(missing))
    if extra:
        errors.append("unexpected -lquadmath on: " + ", ".join(extra))
    if forbidden_hit:
        errors.append("-lquadmath still linked into: " + ", ".join(forbidden_hit))
    absent = [name for name in user_set if name not in by_name]
    if absent:
        errors.append("quadmath users are not targets: " + ", ".join(sorted(absent)))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--builddir", required=True, type=Path)
    parser.add_argument("--meson", required=True)
    parser.add_argument("--openmp", required=True, choices=("true", "false"))
    parser.add_argument(
        "--openmp-local-oracle", required=True, choices=("true", "false")
    )
    parser.add_argument("--kokkos-openmp", default="false", choices=("true", "false"))
    parser.add_argument("--source-root", type=Path)
    parser.add_argument(
        "--quadmath-users",
        default=None,
        help="Comma-separated explicit libquadmath targets. Omit to skip that check.",
    )
    args = parser.parse_args(argv)
    builddir = args.builddir.resolve()
    enabled = args.openmp == "true" or args.openmp_local_oracle == "true"
    if args.quadmath_users is not None and args.source_root is None:
        return _fail(["--quadmath-users requires --source-root"])
    try:
        targets = _run_introspect(args.meson, builddir)
        ninja_edges = _parse_ninja_link_args(builddir)
    except RuntimeError as exc:
        return _fail([str(exc)])
    errors = check_openmp(
        targets,
        ninja_edges,
        enabled,
        builddir,
        kokkos_openmp=(args.kokkos_openmp == "true"),
    )
    if args.quadmath_users is not None:
        users = [item for item in args.quadmath_users.split(",") if item]
        errors.extend(check_quadmath(targets, users, args.source_root))
    if errors:
        return _fail(errors)
    scope = "on" if enabled else "off"
    print(
        f"link flags ok: openmp {scope}, {len(targets)} targets, {len(ninja_edges)} link edges"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
