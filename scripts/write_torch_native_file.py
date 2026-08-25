#!/usr/bin/env python3
"""Write Meson native-file options for Pixi Torch/metatomic builds."""

from __future__ import annotations

import argparse
import pathlib
import re
import site
import sys
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TorchInfo:
    version: str
    cxx11_abi: int | None


def _meson_quote(value: object) -> str:
    text = str(value)
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _meson_list(values: Iterable[object]) -> str:
    return "[" + ", ".join(_meson_quote(value) for value in values) + "]"


def _existing_unique(paths: Iterable[pathlib.Path]) -> list[pathlib.Path]:
    result: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen or not path.exists():
            continue
        seen.add(resolved)
        result.append(path)
    return result


def _torch_tag(version: str) -> str:
    parts = version.split("+", 1)[0].split(".")
    if len(parts) < 2:
        raise ValueError(f"cannot derive torch major.minor from {version!r}")
    return f"torch-{parts[0]}.{parts[1]}"


def _tag_sort_key(path: pathlib.Path) -> tuple[int, ...]:
    match = re.fullmatch(r"torch-(\d+)(?:\.(\d+))?(?:\.(\d+))?", path.name)
    if match is None:
        return (-1,)
    return tuple(int(part) if part is not None else -1 for part in match.groups())


def _choose_torch_extension(
    site_packages: pathlib.Path, package: str, tag: str
) -> pathlib.Path | None:
    base = site_packages / package / "torch"
    exact = base / tag
    if exact.is_dir():
        return exact
    if not base.is_dir():
        return None
    candidates = sorted(
        (candidate for candidate in base.glob("torch-*") if candidate.is_dir()),
        key=_tag_sort_key,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _env_lib_dir(site_packages: pathlib.Path) -> pathlib.Path | None:
    # <prefix>/lib/python3.x/site-packages -> <prefix>/lib
    for parent in site_packages.parents:
        if parent.name == "lib":
            return parent if parent.is_dir() else None
    return None


def _require_dirs(paths: Iterable[pathlib.Path]) -> None:
    missing = [path for path in paths if not path.is_dir()]
    if not missing:
        return
    print("missing required Torch/metatomic paths:", file=sys.stderr)
    for path in missing:
        print(f"  {path}", file=sys.stderr)
    raise SystemExit(2)


def _torch_info(args: argparse.Namespace) -> TorchInfo:
    if args.torch_version is not None:
        abi = None if args.torch_cxx11_abi == "auto" else int(args.torch_cxx11_abi)
        return TorchInfo(version=args.torch_version, cxx11_abi=abi)

    import torch  # type: ignore[import-not-found]

    abi_attr = getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", None)
    abi = None if abi_attr is None else int(bool(abi_attr))
    return TorchInfo(version=torch.__version__, cxx11_abi=abi)


def _site_packages(args: argparse.Namespace) -> pathlib.Path:
    if args.site_packages is not None:
        return args.site_packages
    return pathlib.Path(site.getsitepackages()[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a Meson native file for Pixi Torch/metatomic C++ builds.",
    )
    parser.add_argument("native_file", type=pathlib.Path)
    parser.add_argument(
        "--site-packages",
        type=pathlib.Path,
        help="Python site-packages root. Defaults to the active interpreter env.",
    )
    parser.add_argument(
        "--torch-version",
        help="Torch version used for selecting torch-<major>.<minor> extension dirs.",
    )
    parser.add_argument(
        "--torch-cxx11-abi",
        choices=("auto", "0", "1"),
        default="auto",
        help="Override _GLIBCXX_USE_CXX11_ABI. Defaults to torch._C when importing torch.",
    )
    parser.add_argument(
        "--require-metatomic",
        action="store_true",
        help="Fail if the metatomic, metatensor, torch, or vesin build paths are missing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sp = _site_packages(args)
    torch_info = _torch_info(args)
    tag = _torch_tag(torch_info.version)

    metatensor_torch_dir = _choose_torch_extension(sp, "metatensor", tag)
    metatomic_torch_dir = _choose_torch_extension(sp, "metatomic", tag)
    metatensor_dir = sp / "metatensor"
    vesin_dir = sp / "vesin"

    required_dirs = [
        sp / "torch" / "share" / "cmake",
        sp / "torch" / "lib",
        metatensor_dir / "include",
        metatensor_dir / "lib",
        metatensor_dir / "lib" / "cmake",
        vesin_dir / "include",
        vesin_dir / "lib",
    ]
    if metatensor_torch_dir is not None:
        required_dirs.extend(
            [
                metatensor_torch_dir / "include",
                metatensor_torch_dir / "lib",
                metatensor_torch_dir / "lib" / "cmake",
            ]
        )
    if metatomic_torch_dir is not None:
        required_dirs.extend(
            [
                metatomic_torch_dir / "include",
                metatomic_torch_dir / "lib",
                metatomic_torch_dir / "lib" / "cmake",
            ]
        )
    if args.require_metatomic:
        if metatensor_torch_dir is None:
            required_dirs.append(sp / "metatensor" / "torch" / tag)
        if metatomic_torch_dir is None:
            required_dirs.append(sp / "metatomic" / "torch" / tag)
        _require_dirs(required_dirs)

    cmake_prefixes = [
        sp / "torch" / "share" / "cmake",
        metatensor_dir / "lib" / "cmake",
    ]
    include_dirs = [metatensor_dir / "include", vesin_dir / "include"]
    library_dirs = [sp / "torch" / "lib", metatensor_dir / "lib", vesin_dir / "lib"]

    for package_dir in (metatensor_torch_dir, metatomic_torch_dir):
        if package_dir is None:
            continue
        cmake_prefixes.append(package_dir / "lib" / "cmake")
        include_dirs.append(package_dir / "include")
        library_dirs.append(package_dir / "lib")

    cmake_prefixes = _existing_unique(cmake_prefixes)
    include_dirs = _existing_unique(include_dirs)
    library_dirs = _existing_unique(library_dirs)

    cpp_args = [f"-I{path}" for path in include_dirs]
    if torch_info.cxx11_abi is not None:
        cpp_args.insert(0, f"-D_GLIBCXX_USE_CXX11_ABI={torch_info.cxx11_abi}")

    link_args: list[str] = []
    # The env prefix holds OpenMPI / gfortran. Putting it first in the
    # native-file rpath is not enough on its own (Meson emits its own
    # -rpath earlier), but it is the runtime dir those DSOs live in.
    env_lib = _env_lib_dir(sp)
    if env_lib is not None:
        link_args.extend([f"-L{env_lib}", f"-Wl,-rpath,{env_lib}"])
    for path in library_dirs:
        link_args.extend([f"-L{path}", f"-Wl,-rpath,{path}"])

    # Shared libraries the link pulls in transitively (libfortcuh2 -> libgfortran)
    # are looked up through -rpath-link, not -L, and the toolchain runtime lives
    # in the environment prefix rather than in any of the library_dirs above.
    if env_lib is not None:
        link_args.append(f"-Wl,-rpath-link,{env_lib}")

    args.native_file.parent.mkdir(parents=True, exist_ok=True)
    args.native_file.write_text(
        "[built-in options]\n"
        + f"cmake_prefix_path = {_meson_list(cmake_prefixes)}\n"
        + f"cpp_args = {_meson_list(cpp_args)}\n"
        + f"c_link_args = {_meson_list(link_args)}\n"
        + f"cpp_link_args = {_meson_list(link_args)}\n",
        encoding="utf-8",
    )

    for path in library_dirs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
