#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Verify a tagged source archive and emit its native EasyBuild recipe."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
TAG = re.compile(r"v([0-9]+\.[0-9]+\.[0-9]+)(?:-rc\.[0-9]+)?\Z")
VERSION = re.compile(r"^\s*version: '([0-9]+\.[0-9]+\.[0-9]+)',\s*$", re.M)
CUDA_VERSIONS = ("12.8.0", "12.9.1", "13.3.0")
DEFAULT_CUSOLVER_CUDA = "12.9.1"
# The Kokkos pair of the foss/2026.1 generation and the CUDA toolkit its
# device variant is built with.
KOKKOS_VERSION = "5.1.1"
KOKKOS_CUDA_VERSIONS = ("13.3.0",)
# libgpridge.so links the static Kokkos archives, so the recipe depends on
# their position-independent variants, which kokkos_pic.py derives.
KOKKOS_SUFFIX = "-pic"
# Keep module and site link flags. Open MPI appends its own libraries.
MPI_LINK = r"""if test -n "${EBROOTOPENMPI:-}"; then
    gpr_mpi_link=$(mpicc --showme:link);
    if [[ "$gpr_mpi_link" == *--enable-new-dtags* ]]; then
        gpr_mpi_flags=$(echo "$gpr_mpi_link" | sed 's/--enable-new-dtags/--disable-new-dtags/g;s/ -lmpi *$//');
        export OMPI_LDFLAGS="$gpr_mpi_flags";
        gpr_mpi_link=$(mpicc --showme:link);
        [[ "$gpr_mpi_link" == *--disable-new-dtags* && "$gpr_mpi_link" != *--enable-new-dtags* ]];
    fi;
fi;
"""

# Kokkos CUDA needs the node driver to take precedence over toolkit stubs.
RUNPATH_NOTE = (
    "\n# The link line of this backend requests --enable-new-dtags, so the\n"
    "# binaries carry RUNPATH with the directories EasyBuild adds as RPATH.\n"
    "check_readelf_rpath = False\n"
)


def git(repo: Path, *arguments: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *arguments])


def tag_tree(repo: Path, tag: str) -> tuple[dict, dict, str]:
    if not TAG.fullmatch(tag):
        raise ValueError("tag must be vMAJOR.MINOR.PATCH or vMAJOR.MINOR.PATCH-rc.N")
    ref = "refs/tags/" + tag
    identity = {
        "tag": tag,
        "tag_object": git(repo, "rev-parse", "--verify", ref).decode().strip(),
        "source_commit": git(repo, "rev-parse", "--verify", ref + "^{commit}")
        .decode()
        .strip(),
    }
    algorithm = git(repo, "rev-parse", "--show-object-format").decode().strip()
    tree = {}
    for entry in git(repo, "ls-tree", "-r", "-z", ref).split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, kind, oid = metadata.decode().split()
        if kind != "blob":
            raise ValueError("source tag contains a gitlink: " + name.decode())
        tree[name.decode()] = (mode, oid)
    return identity, tree, algorithm


def blob_digest(data: bytes, algorithm: str) -> str:
    return hashlib.new(
        algorithm, b"blob " + str(len(data)).encode() + b"\0" + data
    ).hexdigest()


def contained_link(path: PurePosixPath, target: str) -> bool:
    link = PurePosixPath(target)
    if link.is_absolute():
        return False
    parts = list(path.parent.parts)
    for part in link.parts:
        if part == "..":
            if not parts:
                return False
            parts.pop()
        elif part != ".":
            parts.append(part)
    return True


def verify_archive(archive: Path, tree: dict, algorithm: str) -> str:
    seen = set()
    prefix = None
    version = None
    with tarfile.open(archive, "r:*") as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError("unsafe archive path: " + member.name)
            if prefix is None:
                prefix = path.parts[0]
            if path.parts[0] != prefix:
                raise ValueError("archive must contain one source root")
            if member.isdir():
                continue
            name = PurePosixPath(*path.parts[1:]).as_posix()
            if name in seen or name not in tree:
                raise ValueError("duplicate or untracked archive member: " + name)
            mode, expected = tree[name]
            if member.issym():
                if mode != "120000" or not contained_link(
                    PurePosixPath(name), member.linkname
                ):
                    raise ValueError("unsafe or unexpected symbolic link: " + name)
                data = member.linkname.encode()
            elif member.isfile() and mode in ("100644", "100755"):
                if bool(member.mode & 0o111) != (mode == "100755"):
                    raise ValueError(
                        "archive executable mode differs from tag: " + name
                    )
                data = stream.extractfile(member).read()
            else:
                raise ValueError("unsupported archive member: " + name)
            if blob_digest(data, algorithm) != expected:
                raise ValueError("archive member differs from tag: " + name)
            seen.add(name)
            if name == "meson.build":
                versions = VERSION.findall(data.decode())
                if len(versions) != 1:
                    raise ValueError("meson.build must declare one project version")
                version = versions[0]
    missing = set(tree) - seen
    if missing:
        raise ValueError("archive omits tracked source: " + sorted(missing)[0])
    if version is None:
        raise ValueError("archive has no project version")
    return version


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


# The CUDA toolkit ships a stub of the driver library so that programs link
# on a node without a GPU. The stub reaches a test two ways: through the
# library path, and through the run path that Meson gives a program in the
# build tree for every directory on its link line, the stub directory among
# them. A test that loads the stub stops at its first CUDA call ("CUDA
# driver is a stub library"). The test step drops the stub directories from
# the library path and puts the driver of the node, as the system loader
# knows it, ahead of everything: the library path is searched before a run
# path. No percent sign: EasyBuild expands templates in these strings.
CUDA_TEST_DRIVER = r"""local_cuda_test_driver = r'''
export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ":" "\n" | sed -e '/\/stubs\/*$/d' -e '/^$/d' | paste -sd: -)";
gpr_driver=$(/sbin/ldconfig -p 2>/dev/null | awk '$1 == "libcuda.so.1" && !path {path=$NF} END {print path}');
gpr_tmp=${TMPDIR:-${CUDA_CACHE_PATH:-}};
if test -n "$gpr_driver" && test -n "$gpr_tmp"; then
    mkdir -p "$gpr_tmp" || exit 1;
    gpr_driver_dir=$(mktemp -d "$gpr_tmp/gpr-cuda-driver.XXXXXXXX") || exit 1;
    for gpr_lib in "$(dirname "$gpr_driver")"/libcuda.so* "$(dirname "$gpr_driver")"/libnvidia*.so*; do
        if test -e "$gpr_lib"; then
            ln -s "$gpr_lib" "$gpr_driver_dir/" || exit 1;
        fi;
    done;
    export LD_LIBRARY_PATH="$gpr_driver_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}";
fi;
'''
"""


def render_recipe(
    tag: str,
    archive: str,
    checksum: str,
    backend: str,
    easyblock: str = "MesonNinja",
    cuda: str | None = None,
    uma: str | None = None,
) -> str:
    """The easyconfig text. ``uma`` adds the UMA oracle: the engine plugin
    built against torch, and Cap'n Proto for its configuration. It names
    where torch comes from: a libtorch variant of uma_dependencies.py
    (``cpu`` or a CUDA tag such as ``cu128``), or ``pytorch`` for the
    PyTorch module of a stack that has one (with ``cuda``, the module built
    for that CUDA toolkit)."""
    if uma is not None and not re.fullmatch(r"cpu|cu[0-9]{3}|pytorch", uma):
        raise ValueError("uma is a libtorch variant (cpu, cuNNN) or pytorch")
    if not TAG.fullmatch(tag):
        raise ValueError("invalid source tag")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.tar\.gz", archive):
        raise ValueError("archive basename must be a plain .tar.gz filename")
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("invalid source archive checksum")
    backend = backend.strip().lower()
    if backend not in ("eigen", "scalapack", "cusolver", "kokkos"):
        raise ValueError(
            "unsupported linear algebra backend: "
            f"{backend!r} (choose eigen, scalapack, cusolver, or kokkos)"
        )
    if backend == "cusolver":
        cuda = cuda or DEFAULT_CUSOLVER_CUDA
        if cuda not in CUDA_VERSIONS:
            raise ValueError("unsupported CUDA runtime version")
    elif backend == "kokkos":
        if cuda is not None and cuda not in KOKKOS_CUDA_VERSIONS:
            raise ValueError("unsupported Kokkos CUDA toolkit version")
    elif cuda is not None:
        raise ValueError("only the cusolver and kokkos backends use CUDA")
    if easyblock not in ("MesonNinja", "EB_gpridge"):
        raise ValueError("unsupported easyblock")
    template = Path(__file__).with_name("GPRidge.eb.in").read_text()
    replacements = {
        "@VERSION@": repr(tag[1:]),
        "@ARCHIVE@": repr(archive),
        "@SHA256@": repr(checksum),
        "@BACKEND@": repr(backend),
        "@MPI_LINK@": MPI_LINK if backend == "scalapack" else "",
        "@MPI@": repr("true" if backend == "scalapack" else "false"),
        "@SUFFIX@": repr(
            ("-kokkos" if backend == "kokkos" else "")
            + ("-CUDA-" + cuda if cuda else "")
            + ("-scalapack" if backend == "scalapack" else "")
        ),
    }
    for marker, value in replacements.items():
        template = template.replace(marker, value)
    if backend == "kokkos":
        device = ("-CUDA-" + cuda if cuda else "") + KOKKOS_SUFFIX
        template += (
            "\n# Kokkos selects the execution space; Kokkos Kernels supplies the\n"
            "# dense products and solves of that space.\n"
            "dependencies += [\n"
            + (f"    ('CUDA', {cuda!r}, '', SYSTEM),\n" if cuda else "")
            + f"    ('Kokkos', {KOKKOS_VERSION!r}, {device!r}),\n"
            f"    ('Kokkos-Kernels', {KOKKOS_VERSION!r}, {device!r}),\n"
            "]\n"
        )
    if backend == "kokkos" and cuda is not None:
        template += (
            "\n# The device implementation compiles with nvcc over the toolchain's\n"
            "# host C++ compiler; Meson reads that pair from a native file.\n"
            "local_cuda_environment = 'export CUDA_CACHE_PATH=\"%(builddir)s/cuda-cache\"; '\n"
            "# No printf format here: EasyBuild leaves a doubled percent sign\n"
            "# as written, so the file would name the compiler %s.\n"
            "local_cuda_native_file = (\n"
            "    '{ echo \"[binaries]\"; '\n"
            "    'echo \"cuda = [\\'$(command -v nvcc)\\', \\'-ccbin\\', '\n"
            "    '\\'$(command -v \"$CXX\")\\']\"; } '\n"
            "    '> \"%(builddir)s/kokkos-cuda.ini\" && '\n"
            ")\n"
            "# The stock Kokkos CUDA easyconfig can install a host library under\n"
            "# its -CUDA- name: on EESSI, CUDA is a build dependency and the\n"
            "# easyblock enables the backend only for a runtime one. Stop before\n"
            "# configuring against such a module.\n"
            "local_kokkos_device_check = (\n"
            "    'grep -Eqs \"set\\\\(Kokkos_DEVICES [^)]*CUDA\" '\n"
            "    '\"$EBROOTKOKKOS\"/lib*/cmake/Kokkos/KokkosConfigCommon.cmake || '\n"
            "    '{ echo \"The Kokkos module has no CUDA device; derive it with '\n"
            "    'kokkos_pic.py --cuda-arch\" >&2; exit 1; }; '\n"
            ")\n"
            "preconfigopts = (local_cuda_environment + local_kokkos_device_check\n"
            "                 + preconfigopts + local_cuda_native_file)\n"
            "configopts += ' --native-file=%(builddir)s/kokkos-cuda.ini'\n"
            "prebuildopts = local_cuda_environment + prebuildopts\n"
            "pretestopts = (local_cuda_environment + CUDA_TEST_DRIVER\n"
            "               + pretestopts)\n"
            "preinstallopts = local_cuda_environment + preinstallopts\n"
        ).replace("CUDA_TEST_DRIVER", "local_cuda_test_driver")
        template = template.replace(
            "local_cuda_native_file = (",
            CUDA_TEST_DRIVER + "local_cuda_native_file = (",
            1,
        )
        template += RUNPATH_NOTE
    elif cuda is not None:
        template += (
            f"\ndependencies += [('CUDA', {cuda!r}, '', SYSTEM)]\n"
            "\n# cuSOLVER loads CUDA libraries at runtime; this recipe compiles no CUDA kernels.\n"
            "local_cuda_environment = 'export CUDA_CACHE_PATH=\"%(builddir)s/cuda-cache\"; '\n"
            "preconfigopts = local_cuda_environment + preconfigopts\n"
            + CUDA_TEST_DRIVER
            + "prebuildopts = local_cuda_environment + prebuildopts\n"
            "pretestopts = (local_cuda_environment + local_cuda_test_driver\n"
            "               + pretestopts)\n"
            "preinstallopts = local_cuda_environment + preinstallopts\n"
        )
    if easyblock == "EB_gpridge":
        template = template.replace(
            "easyblock = 'MesonNinja'", "easyblock = 'EB_gpridge'"
        )
        template += "\npython_bindings = False\ntest_num_processes = 4\n"
    if uma is not None:
        from uma_dependencies import (
            CAPNPROTO_VERSION,
            LIBTORCH_VERSION,
            PYTORCH_MODULE_VERSION,
            libtorch_suffix,
        )

        released = "versionsuffix = "
        start = template.index(released)
        end = template.index("\n", start)
        current = template[start + len(released) : end]
        template = (
            template[:start]
            + released
            + repr(
                ast.literal_eval(current)
                + "-uma"
                + ("" if uma in ("cpu", "pytorch") else "-" + uma)
            )
            + template[end:]
        )
        blas_note = (
            "# With torch in the process the build links the static OpenBLAS of the\n"
            "# toolchain ($EBROOTOPENBLAS) and hides its CBLAS entries, so torch\n"
            "# keeps its own batched products.\n"
        )
        if uma == "pytorch":
            device = "-CUDA-" + cuda if cuda else ""
            template += (
                "\n# The UMA oracle: an engine plugin that links torch and reads its\n"
                "# configuration as a Cap'n Proto message. Torch is the PyTorch module\n"
                "# of the stack; the rgpot build takes it from the module's Python\n"
                "# package directory.\n" + blas_note + "dependencies += [\n"
                f"    ('PyTorch', {PYTORCH_MODULE_VERSION!r}, {device!r}),\n"
                f"    ('CapnProto', {CAPNPROTO_VERSION!r}),\n"
                "]\n"
                "# The compiled model of a package needs libtorch.so, which the engine\n"
                "# does not keep as a dependency, and the PyTorch module does not put\n"
                "# torch's library directory on LIBRARY_PATH as a libtorch module does:\n"
                "# on it, every link records that directory as a run path, so the\n"
                "# drivers find libtorch.so when the package is loaded.\n"
                "local_uma_torch = (\n"
                '    \'export RGPOT_TORCH_ROOT="$(ls -d "$EBROOTPYTORCH"\'\n'
                "    '/lib/python*/site-packages/torch)\"; '\n"
                "    'test -f \"$RGPOT_TORCH_ROOT/version.py\"; '\n"
                "    'export LIBRARY_PATH=\"$RGPOT_TORCH_ROOT/lib${LIBRARY_PATH:+:$LIBRARY_PATH}\"; '\n"
                ")\n"
                "preconfigopts = local_uma_torch + preconfigopts\n"
                "prebuildopts = local_uma_torch + prebuildopts\n"
                "pretestopts = local_uma_torch + pretestopts\n"
                "preinstallopts = local_uma_torch + preinstallopts\n"
                "configopts += ' -Duse_rgpot_uma=true -Duse_capnp=true'\n"
            )
        else:
            template += (
                "\n# The UMA oracle: an engine plugin that links libtorch and reads its\n"
                "# configuration as a Cap'n Proto message. libtorch is the prebuilt C++\n"
                "# distribution; its module sets RGPOT_TORCH_ROOT for the rgpot build.\n"
                + blas_note
                + "dependencies += [\n"
                f"    ('libtorch', {LIBTORCH_VERSION!r}, {libtorch_suffix(uma)!r}, SYSTEM),\n"
                f"    ('CapnProto', {CAPNPROTO_VERSION!r}),\n"
                "]\n"
                "configopts += ' -Duse_rgpot_uma=true -Duse_capnp=true'\n"
            )
        template += (
            "\n# The drivers load the oracle engine from the library directory.\n"
            "sanity_check_paths['files'] += ['lib/libuma_engine.so']\n"
        )
    return template


def write_new(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError("output differs; choose another path: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument(
        "--backend",
        type=str.lower,
        choices=("eigen", "scalapack", "cusolver", "kokkos"),
        default="eigen",
    )
    parser.add_argument(
        "--cuda",
        choices=tuple(dict.fromkeys(CUDA_VERSIONS + KOKKOS_CUDA_VERSIONS)),
        help="cuSOLVER runtime version (default: 12.9.1), or the CUDA toolkit "
        "of a Kokkos device build (default: a host Kokkos build)",
    )
    parser.add_argument(
        "--easyblock", choices=("MesonNinja", "EB_gpridge"), default="MesonNinja"
    )
    parser.add_argument(
        "--uma",
        metavar="VARIANT",
        help="add the UMA oracle; torch from this libtorch variant (cpu, "
        "cu128, ...) or from the PyTorch module of the stack (pytorch)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cuda is not None and args.backend not in ("cusolver", "kokkos"):
        parser.error("--cuda requires --backend cusolver or kokkos")
    identity, tree, algorithm = tag_tree(args.repo, args.tag)
    version = verify_archive(args.archive, tree, algorithm)
    if version != TAG.fullmatch(args.tag)[1]:
        raise ValueError("source tag and Meson project version disagree")
    checksum = sha256(args.archive)
    recipe = render_recipe(
        args.tag,
        args.archive.name,
        checksum,
        args.backend,
        args.easyblock,
        args.cuda,
        args.uma,
    ).encode()
    manifest = dict(
        identity,
        project_version=version,
        source_files=len(tree),
        archive=args.archive.name,
        archive_sha256=checksum,
        backend=args.backend,
        easyblock=args.easyblock,
        recipe_sha256=hashlib.sha256(recipe).hexdigest(),
    )
    if args.backend == "cusolver":
        manifest["cuda"] = args.cuda or DEFAULT_CUSOLVER_CUDA
    elif args.cuda is not None:
        manifest["cuda"] = args.cuda
    write_new(args.output, recipe)
    write_new(
        args.output.with_suffix(".provenance.json"),
        (json.dumps(manifest, indent=2) + "\n").encode(),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
