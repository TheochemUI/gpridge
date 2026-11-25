#!/usr/bin/env python3
"""Verify a vectorized Eigen consumer cannot change GP-NEB results."""

import re
import subprocess
import sys


REQUIRED_LABELS = ("GP-OIE NEB", "GP-OIE NEB (potential)", "OCINEB")
DIGEST_RE = re.compile(
    r"^(?P<label>.+) (?P<kind>trajectory|path) (?P<digest>[0-9a-f]{16})$",
    re.MULTILINE,
)
CALL_RE = re.compile(r"^OCINEB:.* after (?P<calls>\d+) calls", re.MULTILINE)


def parse_report(text: str, source: str) -> tuple[int, dict[str, dict[str, str]]]:
    digests: dict[str, dict[str, str]] = {}
    for match in DIGEST_RE.finditer(text):
        digests.setdefault(match.group("label"), {})[match.group("kind")] = match.group(
            "digest"
        )
    calls = CALL_RE.search(text)
    if calls is None:
        raise RuntimeError(f"{source} did not report its OCINEB call count")
    missing = []
    for label in REQUIRED_LABELS:
        kinds = digests.get(label, {})
        for kind in ("trajectory", "path"):
            if kind not in kinds:
                missing.append(f"{label} {kind}")
    if missing:
        raise RuntimeError(f"{source} did not report " + ", ".join(missing))
    return int(calls.group("calls")), {label: digests[label] for label in REQUIRED_LABELS}


def run_report(executable: str) -> tuple[int, dict[str, dict[str, str]]]:
    completed = subprocess.run(
        [executable], check=True, text=True, stdout=subprocess.PIPE
    )
    return parse_report(completed.stdout, executable)


def compare(
    baseline: tuple[int, dict[str, dict[str, str]]],
    vectorized: tuple[int, dict[str, dict[str, str]]],
) -> str | None:
    baseline_calls, baseline_digests = baseline
    vectorized_calls, vectorized_digests = vectorized
    if baseline_calls != vectorized_calls:
        return (
            "vectorized Eigen interposed libgpr_optim symbols: "
            f"baseline took {baseline_calls} calls, vectorized took {vectorized_calls}"
        )
    for label in REQUIRED_LABELS:
        for kind in ("trajectory", "path"):
            left = baseline_digests[label][kind]
            right = vectorized_digests[label][kind]
            if left != right:
                return (
                    "vectorized Eigen interposed libgpr_optim symbols: "
                    f"{label} {kind} digest {left} became {right}"
                )
    return None


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} BASELINE VECTORIZED")
    baseline = run_report(sys.argv[1])
    vectorized = run_report(sys.argv[2])
    mismatch = compare(baseline, vectorized)
    if mismatch is not None:
        raise SystemExit(mismatch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
