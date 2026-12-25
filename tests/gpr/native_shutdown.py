#!/usr/bin/env python3
"""Require native band searches to run the exit handlers of every rank.

No shared segment of Open MPI may outlive the run either.
"""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", required=True)
parser.add_argument("--probe", required=True)
parser.add_argument("--launcher")
parser.add_argument("--ranks", type=int, default=1)
args = parser.parse_args()
with tempfile.TemporaryDirectory(prefix="gprn-shutdown-") as temporary:
    root = Path(temporary)
    for name, separation in (("reactant", 1.12), ("product", 1.16)):
        (root / f"{name}.con").write_text(
            "0 0\n0 0\n20 20 20\n90 90 90\n0 0\n0 0\n1\n2\n1.00794\n"
            f"H\nCoordinates of Component 1\n0 0 0 0 1\n{separation} 0 0 0 2\n"
        )
    markers = root / "exit-handlers"
    markers.mkdir()
    # Open MPI creates the shared segments of this run here.
    segments = root / "segments"
    segments.mkdir()
    # The probe is preloaded ahead of gprn. Under a sanitizer build the
    # runtime must come first, or ASan aborts before main.
    preload_parts = []
    sanitizer = os.environ.get("GPR_SANITIZER_PRELOAD", "")
    if sanitizer:
        preload_parts.append(sanitizer)
    preload_parts.append(args.probe)
    if os.environ.get("LD_PRELOAD"):
        preload_parts.append(os.environ["LD_PRELOAD"])
    preload = ":".join(preload_parts)
    command = [
        "env",
        f"LD_PRELOAD={preload}",
        f"GPR_TEST_SHUTDOWN_DIRECTORY={markers}",
        f"OMPI_MCA_btl_sm_backing_directory={segments}",
        args.binary,
        "--reactant",
        str(root / "reactant.con"),
        "--product",
        str(root / "product.con"),
        "--potential",
        "lj",
        "--nebmode",
        "gp_oie",
        "--nimages",
        "3",
        "--idpp",
        "false",
        "--climbing-image",
        "false",
        "--converged-force",
        "1000000",
        "--seed-full-chain",
        "true",
        "--max-iterations",
        "1",
        "--output",
        str(root / "band.h5"),
    ]
    if args.launcher:
        command = [args.launcher, "-np", str(args.ranks), "--oversubscribe", *command]
    result = subprocess.run(command, capture_output=True, text=True, timeout=45)
    print(result.stdout)
    print(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"native band search exited {result.returncode}")
    written = list(markers.iterdir())
    if len(written) != args.ranks:
        raise RuntimeError(f"exit handlers ran on {len(written)} of {args.ranks} ranks")
    for path in written:
        if path.read_text() != "exit handlers ran\n":
            raise RuntimeError(f"incomplete exit handler output: {path.name}")
    left = sorted(path.name for path in segments.iterdir())
    if left:
        raise RuntimeError(f"shared segments outlived the run: {left}")
