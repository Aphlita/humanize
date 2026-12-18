"""The files a flow registers, and what a bundle says and checks about them."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from typing import TYPE_CHECKING

import pytest

from hmz.runtime import artifacts, exporting

if TYPE_CHECKING:
    from pathlib import Path


def _epic(tmp_path: Path) -> Path:
    epic = tmp_path / "epic-1"
    epic.mkdir()
    began = {"event": "began", "at": "2026-01-01T00:00:00Z", "flow": "focus"}
    (epic / "epic.jsonl").write_text(json.dumps(began) + "\n")
    return epic


def _registered(epic: Path, name: str, data: bytes) -> artifacts.Artifact:
    kept = artifacts.stored(epic, name, data)
    line = {
        "event": "artifact",
        "at": "2026-01-01T00:00:01Z",
        "name": kept.name,
        "size": kept.size,
        "digest": kept.digest,
    }
    with (epic / "epic.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(line) + "\n")
    return kept


def test_stored_once_per_distinct_bytes(tmp_path: Path) -> None:
    epic = _epic(tmp_path)
    one = _registered(epic, "first.txt", b"same bytes")
    two = _registered(epic, "second.txt", b"same bytes")

    assert one.digest == two.digest
    assert len(list((epic / "artifacts").iterdir())) == 1
    assert [kept.name for kept in artifacts.listed(epic)] == ["first.txt", "second.txt"]


def test_named_refuses_paths_and_control_characters() -> None:
    for bad in ("", "   ", "..", ".", "../escape", "/abs", "\\win", "line\nbreak"):
        with pytest.raises(artifacts.ArtifactRefused):
            artifacts.named(bad)
    assert artifacts.named("  report.csv  ") == "report.csv"


def test_limits_are_checked_when_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    epic = _epic(tmp_path)
    monkeypatch.setattr(artifacts, "MAX_COUNT", 1)
    _registered(epic, "one.txt", b"1")
    with pytest.raises(artifacts.ArtifactRefused):
        _registered(epic, "two.txt", b"2")

    monkeypatch.setattr(artifacts, "MAX_COUNT", 256)
    monkeypatch.setattr(artifacts, "MAX_TOTAL", 3)
    with pytest.raises(artifacts.ArtifactRefused):
        _registered(epic, "three.txt", b"333")


def test_records_are_read_back_from_the_manifest() -> None:
    digest = hashlib.sha256(b"abc").hexdigest()
    manifest = json.dumps(
        {
            "artifacts": {
                "records": [{"name": "a.bin", "size": 3, "digest": digest}],
                "carried": True,
                "omitted": [],
            }
        }
    ).encode()

    records, carried, omitted = exporting._artifact_records(manifest)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]

    assert records == [{"name": "a.bin", "size": 3, "digest": digest}]
    assert carried is True
    assert omitted == []


def test_a_manifest_that_lists_one_digest_twice_is_refused() -> None:
    digest = hashlib.sha256(b"abc").hexdigest()
    manifest = json.dumps(
        {
            "artifacts": {
                "records": [
                    {"name": "a.bin", "size": 3, "digest": digest},
                    {"name": "b.bin", "size": 3, "digest": digest},
                ],
                "carried": False,
            }
        }
    ).encode()

    with pytest.raises(ValueError, match="twice"):
        exporting._artifact_records(manifest)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]


def _archive(
    tmp_path: Path, manifest: dict[str, object], blobs: dict[str, bytes]
) -> Path:
    path = tmp_path / "epic-1.hmzepic"
    told = json.dumps(manifest).encode()
    held = {"manifest.json": told}
    for digest, blob in blobs.items():
        held[f"artifacts/{digest}"] = blob
    with tarfile.open(path, "w:gz") as writing:
        for name, data in held.items():
            info = tarfile.TarInfo(f"epic-1/{name}")
            info.size = len(data)
            writing.addfile(info, io.BytesIO(data))
    return path


def _checked(
    tmp_path: Path, manifest: dict[str, object], blobs: dict[str, bytes]
) -> None:
    archive = _archive(tmp_path, manifest, blobs)
    with tarfile.open(archive, "r:gz") as reading:
        members = reading.getmembers()
        exporting._checked_artifacts(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
            "epic-1", json.dumps(manifest).encode(), reading, members
        )


def _manifest_for(digest: str, size: int, *, carried: bool = True) -> dict[str, object]:
    return {
        "artifacts": {
            "records": [{"name": "a.bin", "size": size, "digest": digest}],
            "carried": carried,
            "omitted": [] if carried else ["a.bin"],
        }
    }


def test_checked_artifacts_accepts_the_bytes_it_says(tmp_path: Path) -> None:
    blob = b"hello artifact"
    digest = hashlib.sha256(blob).hexdigest()
    _checked(tmp_path, _manifest_for(digest, len(blob)), {digest: blob})


def test_checked_artifacts_refuses_other_bytes(tmp_path: Path) -> None:
    blob = b"hello artifact"
    digest = hashlib.sha256(blob).hexdigest()
    with pytest.raises(ValueError, match="not the bytes"):
        _checked(
            tmp_path, _manifest_for(digest, len(blob)), {digest: b"tampered artif"}
        )


def test_checked_artifacts_refuses_a_file_the_manifest_does_not_list(
    tmp_path: Path,
) -> None:
    blob = b"hello artifact"
    digest = hashlib.sha256(blob).hexdigest()
    stray = hashlib.sha256(b"stray").hexdigest()
    with pytest.raises(ValueError, match="does not list"):
        _checked(
            tmp_path, _manifest_for(digest, len(blob)), {digest: blob, stray: b"stray"}
        )


def test_checked_artifacts_refuses_bytes_it_does_not_carry(tmp_path: Path) -> None:
    blob = b"hello artifact"
    digest = hashlib.sha256(blob).hexdigest()
    with pytest.raises(ValueError, match="carries artifacts"):
        _checked(tmp_path, _manifest_for(digest, len(blob)), {})


def test_checked_artifacts_allows_what_the_manifest_says_it_left_behind(
    tmp_path: Path,
) -> None:
    digest = hashlib.sha256(b"hello artifact").hexdigest()
    _checked(tmp_path, _manifest_for(digest, 14, carried=False), {})
