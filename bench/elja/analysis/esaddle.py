import subprocess
import re
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Each environment variable defaults to a repository-relative path.
E = os.environ.get("GPR_SCALAPACK_ENV", str(ROOT / ".pixi/envs/scalapack"))
CLS = os.environ.get(
    "GPR_CLASSICAL_RESULTS", str(ROOT / "bench_data/uma-baker24-classical")
)
FB = os.environ.get("GPR_FIXBOARD_RESULTS", str(ROOT / "bench_data/uma-fixboard"))
FB2 = os.environ.get("GPR_REST_RESULTS", str(ROOT / "bench_data/uma-rest"))


def dump(f, path):
    out = subprocess.run(
        [E + "/bin/h5dump", "-d", path, "-y", "-w", "100000", f],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    ).stdout
    m = re.search(r"DATA \{(.*?)\}", out, re.S)
    if not m:
        return None
    return [float(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]


def peak(f):
    # find max-energy interior image directly from the stored band
    i = 1
    best = None
    while True:
        e = dump(f, "/converged/%d/energy" % i)
        if e is None:
            break
        if best is None or e[0] > best[1]:
            best = (i, e[0])
        i += 1
    return best


print("%-24s %-16s %-16s %s" % ("cell", "E_saddle_gp", "E_saddle_cls", "diff_eV"))
rows = []
for s in sorted(set(os.listdir(FB)) | set(os.listdir(FB2))):
    base = FB if os.path.exists(os.path.join(FB, s, "gpr_neb_out.h5")) else FB2
    g = os.path.join(base, s, "gpr_neb_out.h5")
    c = os.path.join(CLS, s, "gpr_neb_out.h5")
    if not os.path.exists(g):
        continue
    pg = peak(g)
    pc = peak(c) if os.path.exists(c) else None
    if pg is None:
        continue
    if pc:
        print("%-24s %-16.6f %-16.6f %+.6f" % (s, pg[1], pc[1], pg[1] - pc[1]))
    else:
        print("%-24s %-16.6f %-16s %s" % (s, pg[1], "NA", "-"))
