import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "write_torch_native_file.py"


def _mkdirs(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def _make_fake_torch_env(site_packages: Path) -> None:
    _mkdirs(
        [
            site_packages / "torch" / "share" / "cmake",
            site_packages / "torch" / "lib",
            site_packages / "metatensor" / "include",
            site_packages / "metatensor" / "lib" / "cmake",
            site_packages / "metatensor" / "torch" / "torch-2.6" / "include",
            site_packages / "metatensor" / "torch" / "torch-2.6" / "lib" / "cmake",
            site_packages / "metatensor" / "torch" / "torch-2.7" / "include",
            site_packages / "metatensor" / "torch" / "torch-2.7" / "lib" / "cmake",
            site_packages / "metatomic" / "torch" / "torch-2.6" / "include",
            site_packages / "metatomic" / "torch" / "torch-2.6" / "lib" / "cmake",
            site_packages / "metatomic" / "torch" / "torch-2.7" / "include",
            site_packages / "metatomic" / "torch" / "torch-2.7" / "lib" / "cmake",
            site_packages / "vesin" / "include",
            site_packages / "vesin" / "lib",
        ]
    )


def test_native_file_uses_torch_abi_and_exact_extension_tag(
    tmp_path: Path,
) -> None:
    site_packages = tmp_path / "site-packages"
    native_file = tmp_path / "native.ini"
    _make_fake_torch_env(site_packages)

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(native_file),
            "--site-packages",
            str(site_packages),
            "--torch-version",
            "2.7.1+cpu",
            "--torch-cxx11-abi",
            "0",
            "--require-metatomic",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    native = native_file.read_text()
    assert "-D_GLIBCXX_USE_CXX11_ABI=0" in native
    assert str(site_packages / "metatensor" / "torch" / "torch-2.7") in native
    assert str(site_packages / "metatomic" / "torch" / "torch-2.7") in native
    assert str(site_packages / "metatomic" / "torch" / "torch-2.6") not in native
    assert f"-Wl,-rpath,{site_packages / 'torch' / 'lib'}" in native
    # Fake layout has no <prefix>/lib parent, so no env-prefix rpath.

    library_paths = proc.stdout.splitlines()
    assert str(site_packages / "torch" / "lib") in library_paths
    assert (
        str(site_packages / "metatensor" / "torch" / "torch-2.7" / "lib")
        in library_paths
    )
    assert (
        str(site_packages / "metatomic" / "torch" / "torch-2.7" / "lib")
        in library_paths
    )
    assert str(site_packages / "vesin" / "lib") in library_paths


def test_native_file_rpaths_env_prefix_before_torch_libs(tmp_path: Path) -> None:
    prefix = tmp_path / "env"
    site_packages = prefix / "lib" / "python3.12" / "site-packages"
    _make_fake_torch_env(site_packages)
    native_file = tmp_path / "native.ini"

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(native_file),
            "--site-packages",
            str(site_packages),
            "--torch-version",
            "2.7.1+cpu",
            "--torch-cxx11-abi",
            "0",
            "--require-metatomic",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    native = native_file.read_text()
    env_rpath = f"-Wl,-rpath,{prefix / 'lib'}"
    torch_rpath = f"-Wl,-rpath,{site_packages / 'torch' / 'lib'}"
    env_rpath_link = f"-Wl,-rpath-link,{prefix / 'lib'}"
    torch_rpath_link = f"-Wl,-rpath-link,{site_packages / 'torch' / 'lib'}"
    metatomic_rpath_link = (
        f"-Wl,-rpath-link,{site_packages / 'metatomic' / 'torch' / 'torch-2.7' / 'lib'}"
    )
    assert env_rpath in native
    assert native.index(env_rpath) < native.index(torch_rpath)
    assert env_rpath_link in native
    assert torch_rpath_link in native
    assert metatomic_rpath_link in native
    assert native.index(env_rpath_link) < native.index(torch_rpath_link)


def test_native_file_fails_fast_when_required_paths_are_missing(
    tmp_path: Path,
) -> None:
    native_file = tmp_path / "native.ini"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(native_file),
            "--site-packages",
            str(tmp_path / "missing-site-packages"),
            "--torch-version",
            "2.7.1",
            "--torch-cxx11-abi",
            "1",
            "--require-metatomic",
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 2
    assert "missing required Torch/metatomic paths" in proc.stderr
    assert not native_file.exists()
