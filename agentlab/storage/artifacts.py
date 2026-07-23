"""Content-addressed immutable artifacts for one top-level session."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from agentlab.storage.paths import StoragePaths


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    sha256: str
    size: int
    media_type: str = "application/octet-stream"
    display_name: str = ""

    def to_dict(self) -> dict[str, object]:
        return {"sha256": self.sha256, "size": self.size, "media_type": self.media_type, "display_name": self.display_name}


class ArtifactStore:
    def __init__(self, paths: StoragePaths, session_id: str) -> None:
        self.paths = paths
        self.session_id = session_id
        self.paths.ensure_roots()
        self.root = paths.session_root(session_id) / "artifacts"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass

    def put(self, data: bytes, *, media_type: str = "application/octet-stream", display_name: str = "") -> ArtifactRef:
        digest = hashlib.sha256(data).hexdigest()
        path = self.paths.artifact_path(self.session_id, digest)
        if not path.exists():
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                fd = -1
            if fd >= 0:
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                except BaseException:
                    path.unlink(missing_ok=True)
                    raise
        stored = path.read_bytes()
        if hashlib.sha256(stored).hexdigest() != digest:
            raise RuntimeError(f"Artifact digest mismatch: {digest}")
        return ArtifactRef(digest, len(data), media_type, display_name)

    def read(self, ref: ArtifactRef | str) -> bytes:
        digest = ref.sha256 if isinstance(ref, ArtifactRef) else ref
        path = self.paths.artifact_path(self.session_id, digest)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"Artifact digest mismatch: {digest}")
        return data

    def path_for(self, digest: str) -> Path:
        return self.paths.artifact_path(self.session_id, digest)
