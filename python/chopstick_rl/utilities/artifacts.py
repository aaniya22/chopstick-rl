"""Keep run artifacts inside the directory the user chose.

The directory given by the user (``--output-dir``, ``--log-dir``) is the approved
root. It may be absolute, relative, outside the repository or itself a symlink.
Nothing *below* the root may be a symlink, and files are replaced atomically so a
write never goes through an existing symlink or hard link. ``atomic_write`` has no
root, so it accepts no symlink anywhere in the path: pass it resolved paths.
"""

from __future__ import annotations

import os
import secrets
import stat
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path


class UnsafeArtifactPathError(ValueError):
    """Raised before an artifact would be written somewhere unsafe."""


def resolve_root(root: str | Path) -> Path:
    """Resolve an approved artifact directory, which need not exist yet."""
    path = Path(root)
    if path.is_symlink() and not path.exists():
        raise UnsafeArtifactPathError(f"{path} is a dangling or looping symlink")
    resolved = path.resolve()
    for candidate in (resolved, *resolved.parents):
        if candidate.is_symlink() or (candidate.exists() and not candidate.is_dir()):
            raise UnsafeArtifactPathError(f"{candidate} is not a directory")
    return resolved


def _check_entry(root: Path, name: str, *, directory: bool) -> Path:
    relative = Path(name)
    if relative.anchor or not relative.parts or ".." in relative.parts:
        raise UnsafeArtifactPathError(
            f"artifact name must stay inside the output directory: {name!r}"
        )
    current = root
    for index, part in enumerate(relative.parts):
        current = current / part
        if current.is_symlink():
            raise UnsafeArtifactPathError(f"refusing to write through symlink: {current}")
        if not current.exists():
            continue
        if directory or index < len(relative.parts) - 1:
            if not current.is_dir():
                raise UnsafeArtifactPathError(f"{current} exists and is not a directory")
        elif not current.is_file():
            raise UnsafeArtifactPathError(f"{current} exists and is not a regular file")
    return current


def check_artifact_paths(
    root: str | Path,
    *,
    files: Sequence[str] = (),
    directories: Sequence[str] = (),
) -> Path:
    """Validate every artifact below ``root`` before anything is created.

    Returns the resolved root. Write below the returned path, not ``root``: they
    can differ when ``root`` contains ``..`` after a directory that does not
    exist yet.
    """
    resolved = resolve_root(root)
    for name in directories:
        _check_entry(resolved, name, directory=True)
    for name in files:
        _check_entry(resolved, name, directory=False)
    return resolved


@contextmanager
def atomic_write(destination: str | Path) -> Iterator[Path]:
    """Yield a new temporary file that replaces ``destination`` on success.

    A symlink at ``destination`` or in any of its parent directories is rejected
    before missing parents are created. An existing regular file is replaced
    rather than rewritten, so other hard links to it are not modified.
    """
    target = Path(destination)
    for candidate in (target.absolute(), *target.absolute().parents):
        if candidate.is_symlink():
            raise UnsafeArtifactPathError(f"refusing to write through symlink: {candidate}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{secrets.token_hex(8)}.tmp")
    # O_EXCL never opens an existing file or link; 0o666 leaves the umask in charge.
    os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
    try:
        if target.is_file():
            temporary.chmod(stat.S_IMODE(target.stat().st_mode))
        yield temporary
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
