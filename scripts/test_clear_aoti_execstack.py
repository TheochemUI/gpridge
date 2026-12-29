#!/usr/bin/env python3
"""Lock the AOTI wrapper.so GNU_STACK clearer.

Some inductor builds emit PT_GNU_STACK PF_X. glibc 2.41+ on a hardened
kernel refuses mprotect(PROT_EXEC) on the stack. scripts/clear_aoti_execstack.py must
drop PF_X on a stored wrapper.so inside a .pt2.
"""

from __future__ import annotations

import struct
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
    text = (subprojects / "rgpot.wrap").read_text()
    # Each revision descends from cada5ed3, which descends from 13ccdf98
    # (atomic archive publication) and keeps the UmaPot PT_GNU_STACK
    # clearer: cada5ed3 itself, and bac9eaf2 (139 commits ahead, 0 behind).
    # db33c283 (the CP2K arm) descends from 25e869fb, and c481dd39 is
    # 98b9aae1 plus the soversion index lookup.
    verified = (
        "cada5ed377c6b4796ec82a1beddb40aac3933c9f",
        "bac9eaf268773fb690a134b995dcf78964223744",
        "25e869fbee670bbee11a8eb6a2c8d2d911904a91",
        "db33c283cf40d0e0e4273043039b7db4166a4105",
        "8d14b196eb1981872403b03ba582c53f28e994b9",
        "b43dc22faf60726bd18f2bac105395afcf55b703",
        "98b9aae119668dc9d52d1f774ae33f975474eb13",
        "c481dd39c59d3dbb3f547ac557c63dad7441d307",
        # develop: fixed-shape UmaPot, still carries aoti_execstack.hpp.
        "e75577bdbabb82b956d400e677308a2a389a4d72",
        # fix/schema-ordinal-ledger. UmaPot still carries aoti_execstack.hpp,
        # and PotentialConfig uses the potentials-schema 7fa9046 arm names.
        "69274a29d3c6f3785d8b2fb1b58f28c582b507bd",
        # develop eb357630 descends from e75577bd and still ships
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "eb3576308e9d31df8ebfc573c206ebe3da69805d",
        # Unmerged engine ABI stamp head, based on d92589ed, retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "0fdb413a30b7070eefe5fa6d09e9fbf686342079",
        # develop merge of rgpot#365 (b900d3fe + 0fdb413a), retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "fca10042c9345dbaeafdd150bfa0deb22f43a0d2",
        # fca10042 plus the torch 2.8 constants-blob fix, retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "39de3cde166be91a322be17a231936eb0768b431",
        # develop with the UMA device check, retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "066fc855d3deed9b650258b2738edfd0e8cd89cd",
        # develop with the UMA-only build option, retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "cc16c45c7a9468d3a63ddd690628e58d092451be",
        # cc16c45c plus the Metatomic variance fix. UmaPot still carries
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "fcc3cd4fdeb601e48b5ebe33fdaf5d3d089c9894",
        # Merged rgpot#430 carries the Metatomic variance fix and retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "fdf862ace9d504f438132c8745a30d214d00e8bf",
        # develop with the rgconf schema and ORCACPot, retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "4a5a73212d650c73733c6b6751bc6d3d84675120",
        # develop with halfshell contraction off and soversion 11, retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "69cc22c3af10c6e605d3c1cc107e60f4e5f54ce1",
        # develop with FeHe virial stress, linkcell Apple thread fix, and
        # fp-contract-once, retains CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "a96be08d1a9e14813951bf5b35786ca885129401",
        # develop at v3.9.0+ (2fb6bcdb -> aedccddb -> 236783a0), retains
        # CppCore/rgpot/UmaPot/aoti_execstack.hpp.
        "2fb6bcdbebe31d6a1be5504aa67cfe26ea167aef",
        "aedccdbdda37173a7bb7dc34c6c27e602acf7e41",
        "236783a0a3d8487c9dd057b1ed60cc0ea2d63d1e",
        # The shared exponential pin keeps the PT_GNU_STACK check in aoti_unpack.hpp.
        "cc3358c563e3512f4e1b0444b0b9ca9110469d19",
        # The neighbour pins match the shared libraries used by the drivers.
        "f080daa33ca07d9df7381e99eb14420aea6550df",
        "90c0717e2b1551972abc6c22e9658992d946fbd0",
        "4edbdb140c3e61e6d74a3309544c61c677fa30ae",
    )
    if not any(f"revision = {rev}" in text for rev in verified):
        print(
            "rgpot.wrap does not pin a revision verified to carry the UmaPot "
            "execstack clearer",
            file=sys.stderr,
        )
        return 1
    # Once meson has fetched the pinned source, the clearer must be in it.
    source = subprojects / "rgpot"
    clearer = source / "CppCore" / "rgpot" / "UmaPot" / "aoti_execstack.hpp"
    if source.is_dir() and not clearer.is_file():
        print(f"pinned rgpot source lacks {clearer}", file=sys.stderr)
        return 1
    print("test_clear_aoti_execstack: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
