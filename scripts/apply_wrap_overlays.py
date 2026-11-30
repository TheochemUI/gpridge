#!/usr/bin/env python3
"""Reapply wrap overlays after meson dist archives a git pin.

``meson dist --include-subprojects`` packs a wrap-git checkout with
``git archive`` when ``meson.build`` is a tracked file. ``diff_files`` and
``patch_directory`` are applied only in the worktree, so the archive ships
the pin without them. Meson treats an existing subproject directory as
final and does not apply the wrap again. Configuring that tree fails on
options the overlay added, including ``linkcell:use_openmp``.

The same drop hits every wrap-git diff (linkcell, minimage, rgpot) and any
patch_directory whose files are untracked once upstream ships
``meson.build``. This script runs from ``meson.add_dist_script`` and puts
those overlays back onto the staged tree. A diff that is already present
is left alone. A diff that applies neither forwards nor backwards fails
the dist. ``patch -F0`` refuses a fuzzy second match. When several
``diff_files`` touch the same lines, whether they are already present is
decided by reversing them from last to first on a copy of the tree.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WrapOverlay:
    wrap_path: Path
    directory: str
    diff_files: tuple[str, ...]
    patch_directory: str | None

    def subproject_dir(self) -> Path:
        _reject_lexical_escape(self.directory, "wrap directory escapes the dist root")
        return self.wrap_path.parent / self.directory

    def package_root(self) -> Path:
        return self.wrap_path.parent / "packagefiles"


def _fail(message: str) -> None:
    raise SystemExit(f"apply_wrap_overlays: {message}")


def _reject_lexical_escape(name: str, message: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        _fail(f"{message}: {name}")
    return path


def _overlay_path(name: str) -> Path:
    return _reject_lexical_escape(name, "overlay path must stay under packagefiles")


def _parse_wrap(path: Path) -> WrapOverlay | None:
    kind = ""
    values: dict[str, str] = {}
    in_wrap = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            if not kind:
                kind = name
                in_wrap = name.startswith("wrap-")
            else:
                in_wrap = False
            continue
        if in_wrap and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    if not kind.startswith("wrap-") or kind == "wrap-redirect":
        return None
    if "patch_directory" in values and "patch_filename" in values:
        _fail(f"{path} sets both patch_directory and patch_filename")
    diff_files = tuple(
        item.strip() for item in values.get("diff_files", "").split(",") if item.strip()
    )
    patch_directory = values.get("patch_directory", "").strip() or None
    if not diff_files and patch_directory is None:
        return None
    directory = values.get("directory", path.stem)
    _reject_lexical_escape(directory, "wrap directory escapes the dist root")
    return WrapOverlay(
        wrap_path=path,
        directory=directory,
        diff_files=diff_files,
        patch_directory=patch_directory,
    )


def iter_wraps(root: Path) -> list[Path]:
    sub = root / "subprojects"
    if not sub.is_dir():
        return []
    found = sorted(sub.glob("*.wrap"))
    for child in sorted(path for path in sub.iterdir() if path.is_dir()):
        nested = child / "subprojects"
        if nested.is_dir():
            found.extend(sorted(nested.glob("*.wrap")))
    return found


def overlays(root: Path) -> list[WrapOverlay]:
    parsed = []
    for wrap in iter_wraps(root):
        overlay = _parse_wrap(wrap)
        if overlay is not None:
            parsed.append(overlay)
    return parsed


def _listed_files(root: Path, overlay: WrapOverlay) -> list[Path]:
    files: list[Path] = []
    package_root = overlay.package_root()
    for name in overlay.diff_files:
        path = package_root / _overlay_path(name)
        if not path.is_file():
            _fail(f"diff file missing: {path}")
        files.append(path)
    if overlay.patch_directory is not None:
        directory = package_root / _overlay_path(overlay.patch_directory)
        if not directory.is_dir():
            _fail(f"patch directory missing: {directory}")
        copied = sorted(path for path in directory.rglob("*") if path.is_file())
        if not copied:
            _fail(f"patch directory is empty: {directory}")
        files.extend(copied)
    for path in files:
        if not path.is_relative_to(root):
            _fail(f"overlay escapes the dist root: {path}")
    return files


def manifest_entries(root: Path) -> list[str]:
    """Paths of every wrap diff_file and patch_directory file under root."""
    entries = []
    for overlay in overlays(root):
        for path in _listed_files(root, overlay):
            entries.append(path.relative_to(root).as_posix())
    unique = sorted(set(entries))
    if len(unique) != len(entries):
        _fail("two wraps list the same overlay path")
    return unique


def diff_targets(root: Path) -> set[Path]:
    """Paths in the staged subprojects that the active wrap diffs modify."""
    targets = set()
    for overlay in overlays(root):
        checkout = overlay.subproject_dir()
        if not checkout.is_dir():
            continue
        for name in overlay.diff_files:
            patch_file = overlay.package_root() / _overlay_path(name)
            records = subprocess.check_output(
                ["git", "apply", "--numstat", "-z", "--", str(patch_file)],
                cwd=root,
            )
            for record in records.rstrip(b"\0").split(b"\0"):
                if record:
                    relative = _reject_lexical_escape(
                        os.fsdecode(record.split(b"\t", 2)[2]),
                        "diff target escapes checkout",
                    )
                    targets.add(checkout / relative)
    return targets


def _copy_patch_directory(source: Path, destination: Path) -> None:
    for path in sorted(item for item in source.rglob("*") if item.is_file()):
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _run_patch(
    directory: Path,
    patch_file: Path,
    *,
    reverse: bool,
    dry_run: bool,
) -> subprocess.CompletedProcess[str]:
    command = [
        "patch",
        "--no-backup-if-mismatch",
        "-F0",
        "-l",
        "-f",
        "-p1",
        "--input",
        str(patch_file),
    ]
    if reverse:
        command.append("--reverse")
    if dry_run:
        command.append("--dry-run")
    return subprocess.run(
        command,
        cwd=directory,
        check=False,
        capture_output=True,
        text=True,
    )


def _patch_directions(
    directory: Path, patch_file: Path
) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str]]:
    forward = _run_patch(directory, patch_file, reverse=False, dry_run=True)
    backward = _run_patch(directory, patch_file, reverse=True, dry_run=True)
    return forward, backward


def _patch_state(
    forward: subprocess.CompletedProcess[str],
    backward: subprocess.CompletedProcess[str],
) -> str:
    forward_ok = forward.returncode == 0
    backward_ok = backward.returncode == 0
    if forward_ok and not backward_ok:
        return "absent"
    if backward_ok and not forward_ok:
        return "present"
    return "unclean"


def _fail_unclean(
    directory: Path,
    patch_file: Path,
    forward: subprocess.CompletedProcess[str],
    backward: subprocess.CompletedProcess[str],
) -> None:
    _fail(
        f"{patch_file} does not apply cleanly to {directory}\n"
        f"forward:\n{forward.stdout}\n{forward.stderr}\n"
        f"reverse:\n{backward.stdout}\n{backward.stderr}"
    )


def _apply_diff(directory: Path, patch_file: Path) -> None:
    forward, backward = _patch_directions(directory, patch_file)
    state = _patch_state(forward, backward)
    if state == "absent":
        _apply_forward(directory, patch_file)
        return
    if state == "present":
        print(f"apply_wrap_overlays: {patch_file.name} already applied in {directory}")
        return
    _fail_unclean(directory, patch_file, forward, backward)


def _apply_forward(directory: Path, patch_file: Path) -> None:
    applied = _run_patch(directory, patch_file, reverse=False, dry_run=False)
    if applied.returncode != 0:
        _fail(
            f"failed to apply {patch_file} in {directory}\n"
            f"{applied.stdout}\n{applied.stderr}"
        )
    print(f"apply_wrap_overlays: applied {patch_file.name} to {directory}")


def _copied_tree(directory: Path, temporary: Path) -> Path:
    probe = temporary / "tree"
    shutil.copytree(directory, probe, symlinks=True)
    return probe


def _series_reverses(directory: Path, patch_files: list[Path]) -> bool:
    """True when every diff is present, last to first.

    Each present diff is undone on a copy before the previous one is
    checked. Reversing an earlier diff against the fully patched tree
    fails once a later diff overlaps it.
    """
    with tempfile.TemporaryDirectory() as temporary:
        probe = _copied_tree(directory, Path(temporary))
        for patch_file in reversed(patch_files):
            forward, backward = _patch_directions(probe, patch_file)
            if _patch_state(forward, backward) != "present":
                return False
            undone = _run_patch(probe, patch_file, reverse=True, dry_run=False)
            if undone.returncode != 0:
                _fail(
                    f"failed to reverse {patch_file} in {directory}\n"
                    f"{undone.stdout}\n{undone.stderr}"
                )
        return True


def _series_forwards(directory: Path, patch_files: list[Path]) -> bool:
    with tempfile.TemporaryDirectory() as temporary:
        probe = _copied_tree(directory, Path(temporary))
        for patch_file in patch_files:
            forward, backward = _patch_directions(probe, patch_file)
            if _patch_state(forward, backward) != "absent":
                return False
            applied = _run_patch(probe, patch_file, reverse=False, dry_run=False)
            if applied.returncode != 0:
                _fail(
                    f"failed to apply {patch_file} in {directory}\n"
                    f"{applied.stdout}\n{applied.stderr}"
                )
        return True


def _applied_prefix(directory: Path, patch_files: list[Path]) -> int | None:
    for length in range(len(patch_files) - 1, 0, -1):
        if _series_reverses(directory, patch_files[:length]) and _series_forwards(
            directory, patch_files[length:]
        ):
            return length
    return None


def _fail_series(directory: Path, patch_files: list[Path]) -> None:
    for patch_file in patch_files:
        forward, backward = _patch_directions(directory, patch_file)
        if _patch_state(forward, backward) == "unclean":
            _fail_unclean(directory, patch_file, forward, backward)
    _fail(
        f"diff_files do not apply cleanly to {directory}; "
        "checked in reverse order they are neither applied nor absent"
    )


def _apply_diffs(directory: Path, patch_files: list[Path]) -> None:
    if not patch_files:
        return
    if len(patch_files) == 1:
        _apply_diff(directory, patch_files[0])
        return
    if _series_reverses(directory, patch_files):
        if _series_forwards(directory, patch_files):
            _fail(f"diff_files apply both forwards and backwards in {directory}")
        for patch_file in patch_files:
            print(
                f"apply_wrap_overlays: {patch_file.name} already applied in {directory}"
            )
        return
    if _series_forwards(directory, patch_files):
        for patch_file in patch_files:
            _apply_forward(directory, patch_file)
        return
    prefix = _applied_prefix(directory, patch_files)
    if prefix is None:
        _fail_series(directory, patch_files)
    for patch_file in patch_files[:prefix]:
        print(f"apply_wrap_overlays: {patch_file.name} already applied in {directory}")
    for patch_file in patch_files[prefix:]:
        _apply_forward(directory, patch_file)


def apply_overlays(root: Path) -> list[str]:
    """Apply overlays onto subproject directories that the dist packed.

    Returns the manifest of overlay paths. A wrap whose checkout was not
    packed stays as a wrap file plus its packagefiles; nothing is created
    in its place.
    """
    specs = overlays(root)
    if any(spec.diff_files for spec in specs) and shutil.which("patch") is None:
        _fail("the patch command is required to apply wrap diff_files")
    entries = manifest_entries(root)
    for spec in specs:
        destination = spec.subproject_dir()
        if not destination.is_relative_to(root):
            _fail(f"wrap directory escapes the dist root: {destination}")
        if not destination.is_dir():
            print(
                f"apply_wrap_overlays: {destination.name} is not in this dist; "
                "keeping its overlay files for a later download"
            )
            continue
        if spec.patch_directory is not None:
            source = spec.package_root() / _overlay_path(spec.patch_directory)
            _copy_patch_directory(source, destination)
            print(f"apply_wrap_overlays: copied {source} onto {destination}")
        _apply_diffs(
            destination,
            [spec.package_root() / _overlay_path(name) for name in spec.diff_files],
        )
    return entries


def main() -> None:
    try:
        dist_root = Path(os.environ["MESON_DIST_ROOT"]).resolve()
    except KeyError:
        _fail("MESON_DIST_ROOT is not set")
    source = os.environ.get("MESON_SOURCE_ROOT")
    if source and Path(source).resolve() == dist_root:
        _fail(
            "refusing to edit the source tree; MESON_DIST_ROOT must be the staging dir"
        )
    entries = apply_overlays(dist_root)
    manifest = dist_root / "subprojects" / "wrap-overlay-manifest.txt"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(f"{entry}\n" for entry in entries), encoding="utf-8")
    print(f"apply_wrap_overlays: wrote {manifest} ({len(entries)} paths)")


if __name__ == "__main__":
    main()
