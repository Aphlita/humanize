"""Files a flow registers as results of the run, kept beside the run itself.

A flow hands over a name and the bytes; this keeps the bytes once, under their SHA-256, and
the run's record says what was registered. The name is what a person reads -- it is carried
in the manifest and shown by whatever lists a run's artifacts -- while the bytes are found
by digest, so the same file registered twice is one file on disk.

What is kept is bounded, and the bound is held where the bytes are registered rather than
where they are exported: a run that could register without limit would fill the disk it
runs on before anybody asked it to export anything.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .epic import JOURNAL

__all__ = [
    "ARTIFACTS",
    "MAX_BYTES",
    "MAX_COUNT",
    "MAX_TOTAL",
    "Artifact",
    "ArtifactRefused",
    "listed",
    "stored",
]

#: Where a run's artifact bytes are kept, inside the run's own directory.
ARTIFACTS = "artifacts"

#: The largest single file a flow may register, in bytes.
MAX_BYTES = 64 * 1024 * 1024

#: How many distinct files one run may register.
MAX_COUNT = 256

#: How many bytes of distinct files one run may register.
MAX_TOTAL = 256 * 1024 * 1024

#: The longest name a registration may be given.
_NAME = 255

#: One lock per run directory, so that two threads registering at once count what the other
#: kept before deciding whether there is room for one more.
_LOCKS: dict[Path, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class ArtifactRefused(ValueError):  # noqa: N818 -- named for what happened, as Refused is
    """A registration the run cannot take: too large, too many, or not named a file."""


@dataclass(frozen=True, slots=True)
class Artifact:
    """One file a run registered.

    Attributes:
      name: What the flow called it, as a reader is shown it.
      size: Its size in bytes.
      digest: Its SHA-256, hex, which is the name it is kept under.
    """

    name: str
    size: int
    digest: str

    @property
    def member(self) -> str:
        """The name this file goes under in a bundle that carries it."""
        return f"{ARTIFACTS}/{self.digest}"


def named(name: str) -> str:
    """A registration name, checked and as it is kept.

    Args:
      name: What the flow called the file.

    Returns:
      The name without surrounding space.

    Raises:
      ArtifactRefused: If it is not a string, is empty, or is too long, or if it is a path
        rather than a name -- a root, `..` or a separator -- since what it names is kept by
        digest and only shown, and a name that reads as a path invites somebody to follow it.
    """
    shown = name.strip()
    if not shown:
        raise ArtifactRefused("an artifact needs a name")
    if len(shown) > _NAME:
        raise ArtifactRefused(f"an artifact's name is at most {_NAME} characters")
    if "\x00" in shown or "\n" in shown or "\r" in shown:
        raise ArtifactRefused("an artifact's name has no control characters")
    if shown in {".", ".."} or shown.startswith(("/", "\\")):
        raise ArtifactRefused("an artifact's name is a name, not a path")
    if "/" in shown or "\\" in shown:
        raise ArtifactRefused("an artifact's name holds no separator")
    return shown


def directory(epic: Path) -> Path:
    """Where one run's artifact bytes are kept.

    Args:
      epic: The run, by the directory it is written in.

    Returns:
      The directory, which may not exist yet.
    """
    return epic / ARTIFACTS


def listed(epic: Path) -> list[Artifact]:
    """What one run recorded as registered, in the order it recorded it.

    Args:
      epic: The run, by the directory it is written in.

    Returns:
      One entry per registration line; a line that cannot be read is left to whoever reads
      the record whole, which is where a record that is not whole is said to be so.
    """
    try:
        lines = (epic / JOURNAL).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    kept: list[Artifact] = []
    for line in lines.splitlines():
        try:
            told: object = json.loads(line)
        except ValueError:
            continue
        if not isinstance(told, dict):
            continue
        said = cast("dict[str, Any]", told)
        if said.get("event") != "artifact":
            continue
        name = said.get("name")
        size = said.get("size")
        digest = said.get("digest")
        if isinstance(name, str) and isinstance(size, int) and isinstance(digest, str):
            kept.append(Artifact(name=name, size=size, digest=digest))
    return kept


def stored(epic: Path, name: str, data: bytes) -> Artifact:
    """Keeps one file's bytes for a run, and says what the run registered.

    Args:
      epic: The run, by the directory it is written in.
      name: What the flow calls the file.
      data: Its bytes.

    Returns:
      What was registered.

    Raises:
      ArtifactRefused: If the file is more than :data:`MAX_BYTES`, if the run already keeps
        :data:`MAX_COUNT` distinct files, or if keeping it would take the run past
        :data:`MAX_TOTAL` bytes.
      OSError: If it cannot be written.
    """
    shown = named(name)
    blob = bytes(data)
    size = len(blob)
    if size > MAX_BYTES:
        raise ArtifactRefused(
            f"an artifact is at most {MAX_BYTES} bytes, and {shown} is {size}"
        )
    digest = hashlib.sha256(blob).hexdigest()
    lock = _lock_for(epic)
    with lock:
        root = directory(epic)
        root.mkdir(parents=True, exist_ok=True)
        kept = [one for one in root.iterdir() if one.is_file()]
        target = root / digest
        if target.is_file():
            return Artifact(name=shown, size=size, digest=digest)
        if len(kept) >= MAX_COUNT:
            raise ArtifactRefused(
                f"a run keeps at most {MAX_COUNT} artifacts, and keeps {len(kept)}"
            )
        total = sum(one.stat().st_size for one in kept)
        if total + size > MAX_TOTAL:
            raise ArtifactRefused(
                f"a run keeps at most {MAX_TOTAL} bytes of artifacts, and {shown} would "
                f"take it past that"
            )
        _write(target, blob)
    return Artifact(name=shown, size=size, digest=digest)


def _lock_for(epic: Path) -> threading.Lock:
    """The lock guarding one run's artifact directory."""
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(epic, threading.Lock())


def _write(target: Path, blob: bytes) -> None:
    """Writes bytes where nothing can read them half written."""
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(handle, "wb") as writing:
            writing.write(blob)
            writing.flush()
            os.fsync(writing.fileno())
        Path(temporary).replace(target)
    finally:
        with contextlib.suppress(OSError):
            Path(temporary).unlink(missing_ok=True)
