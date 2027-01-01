#!/usr/bin/env python3
"""Lock the AOTI wrapper.so GNU_STACK clearer.

Some inductor builds emit PT_GNU_STACK PF_X. glibc 2.41+ on a hardened
kernel refuses mprotect(PROT_EXEC) on the stack. scripts/clear_aoti_execstack.py must
drop PF_X on a stored wrapper.so inside a .pt2.
"""

from __future__ import annotations

import configparser
import hashlib
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from clear_aoti_execstack import (  # noqa: E402
    clear_elf_gnu_stack,
    clear_pt2_execstack,
    elf_needs_gnu_stack_clear,
)


def _elf64_with_gnu_stack(flags: int) -> bytes:
    data = bytearray(120)
    data[0:4] = b"\x7fELF"
    data[4] = 2
    data[5] = 1
    data[6] = 1
    struct.pack_into("<HHI", data, 16, 3, 62, 1)
    struct.pack_into("<Q", data, 32, 64)
    struct.pack_into("<H", data, 52, 64)
    struct.pack_into("<HH", data, 54, 56, 1)
    struct.pack_into("<II", data, 64, 0x6474E551, flags)
    return bytes(data)


def main() -> int:
    raw = _elf64_with_gnu_stack(7)
    if not elf_needs_gnu_stack_clear(raw):
        print("fixture ELF does not report PF_X", file=sys.stderr)
        return 1
    out = clear_elf_gnu_stack(raw)
    if elf_needs_gnu_stack_clear(out) or struct.unpack_from("<I", out, 68)[0] != 6:
        print("clear_elf_gnu_stack did not drop PF_X", file=sys.stderr)
        return 1
    rw = _elf64_with_gnu_stack(6)
    if clear_elf_gnu_stack(rw) != rw or elf_needs_gnu_stack_clear(rw):
        print("RW GNU_STACK was rewritten", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as td:
        pt2 = Path(td) / "traced.pt2"
        with zipfile.ZipFile(pt2, "w") as z:
            info = zipfile.ZipInfo("model/foo.wrapper.so")
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, raw)
            z.writestr("model/data.pkl", b"meta")
        if clear_pt2_execstack(pt2) is not True:
            print("first clear_pt2_execstack returned False", file=sys.stderr)
            return 1
        if clear_pt2_execstack(pt2) is not False:
            print("second clear_pt2_execstack was not idempotent", file=sys.stderr)
            return 1
        with zipfile.ZipFile(pt2) as z:
            blob = z.read("model/foo.wrapper.so")
        if (
            elf_needs_gnu_stack_clear(blob)
            or struct.unpack_from("<I", blob, 68)[0] != 6
        ):
            print("rewritten wrapper.so still has PF_X", file=sys.stderr)
            return 1
    subprojects = Path(__file__).resolve().parents[1] / "subprojects"
    pin = configparser.ConfigParser(interpolation=None)
    pin.read(subprojects / "rgpot.wrap", encoding="utf-8")
    revision = pin.get("wrap-git", "revision", fallback="")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        print("pin rgpot to a full commit ID", file=sys.stderr)
        return 1

    url = pin.get("wrap-git", "url")
    script = (SCRIPTS / "clear_aoti_execstack.py").read_text(encoding="utf-8")
    if f"rgpot-aoti @ git+{url}@{revision}#subdirectory=tools/aoti" not in script:
        print("standalone and configured AOTI helpers differ", file=sys.stderr)
        return 1

    # Check the Python implementation and the two C++ loader headers.
    source = subprojects / "rgpot"
    if source.is_dir():
        if (source / ".git").exists():
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=source, text=True
            )
            if head.strip() != revision:
                print(f"rgpot checkout differs from {revision}", file=sys.stderr)
                return 1
        helper = source / "tools" / "aoti" / "src" / "rgpot_aoti" / "__init__.py"
        loaded = Path(sys.modules[clear_pt2_execstack.__module__].__file__).resolve()
        digest = "9370364b18b90ea907e4c72b5128cb4dfdf31008529cc3389d1bd0d01fc61e27"
        if (
            loaded != helper.resolve()
            or hashlib.sha256(loaded.read_bytes()).hexdigest() != digest
        ):
            print(f"unexpected AOTI helper {loaded}", file=sys.stderr)
            return 1
        uma = source / "CppCore" / "rgpot" / "UmaPot"
        expected = {
            "aoti_execstack.hpp": "1fec6c046e3d10ea6388f5bd4e7017a0a61a2185982c27bfe1cecab2c976cc90",
            "aoti_unpack.hpp": "7d03a3d9a90efca5ceb69fec8f6ae860187d85442d2a0498d4ee38644bb98a81",
        }
        for name, digest in expected.items():
            path = uma / name
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest
            ):
                print(f"missing or changed rgpot source {path}", file=sys.stderr)
                return 1
    print("test_clear_aoti_execstack: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
