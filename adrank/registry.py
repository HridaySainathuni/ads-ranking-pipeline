"""Local-filesystem model registry: versioned artifacts and serving pointers.

Layout under the registry root:

    versions/<version>/model.onnx       the artifact, copied at registration
    versions/<version>/model.calib.npz  calibration sidecar, when present
    versions/<version>/metadata.json    lineage and offline metrics
    pointers.json                       champion / candidate / deployment

A registered version is immutable: registering the same version twice
raises instead of overwriting, so a version name always means the same
bytes. The SHA-256 of the artifact (and the sidecar) is recorded in the
metadata and rechecked whenever a version is resolved for serving, so a
corrupted or hand-edited file fails loudly instead of serving silently.

Promotion is a pointer move, not a file copy. ``pointers.json`` names the
champion version serving loads, the candidate version shadow/canary may
route to, the previous champion (so a bad promotion can roll back), and
the deployment state (mode, canary share, rollback reason) that
``adrank/serving.py`` restores on startup. Pointer writes are atomic
(write a temp file in the same directory, then ``os.replace``), so a
crash mid-write cannot leave a half-written pointers file.

This is a local registry for one serving process on one filesystem. It is
not a hosted registry: no access control, no cross-machine consistency,
no locking between concurrent writers. Those limits are stated, not
hidden, and the metadata records enough lineage (git SHA, training data
window, AUC / normalized entropy / calibration, ONNX parity diff, the
calibration curve) for a hosted registry to be adopted later without
re-registering history.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
DEPLOYMENT_MODES = ("champion_only", "shadow", "canary", "rolled_back")
ROLES = ("champion", "candidate")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_version(version: str) -> str:
    if not _VERSION_RE.match(version) or ".." in version:
        raise ValueError(
            f"invalid version {version!r}: use letters, digits, '.', '_' or '-', "
            "starting with a letter or digit, no path separators"
        )
    return version


def _validate_curve(curve: dict) -> dict:
    try:
        x = [float(v) for v in curve["x"]]
        y = [float(v) for v in curve["y"]]
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError("calibration_curve must be {'x': [...], 'y': [...]} of numbers") from err
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("calibration_curve x and y must have the same length, at least 2")
    if any(b < a for a, b in zip(x, x[1:], strict=False)):
        raise ValueError("calibration_curve x must be non-decreasing")
    if any(b < a for a, b in zip(y, y[1:], strict=False)) or any(not 0.0 <= v <= 1.0 for v in y):
        raise ValueError("calibration_curve y must be non-decreasing probabilities in [0, 1]")
    return {"x": x, "y": y}


@dataclass(frozen=True)
class ModelVersion:
    """Lineage and offline metrics recorded for one registered version."""

    version: str
    git_sha: str
    training_data_window: str
    auc: float
    normalized_entropy: float
    calibration_ratio: float
    onnx_parity_diff: float
    artifact_sha256: str
    artifact_size_bytes: int
    calibration_curve: dict = field(default_factory=lambda: {"x": [0.0, 1.0], "y": [0.0, 1.0]})
    calibration_sha256: str | None = None
    feature_columns: tuple[str, ...] = ()
    registered_at: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["feature_columns"] = list(self.feature_columns)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> ModelVersion:
        data = dict(data)
        data["feature_columns"] = tuple(data.get("feature_columns") or ())
        return cls(**data)


class ModelRegistry:
    """Register immutable model versions and move champion/candidate pointers."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.versions_dir = self.root / "versions"
        self.pointers_path = self.root / "pointers.json"

    # -- registration ---------------------------------------------------

    def register(
        self,
        version: str,
        artifact_path: Path | str,
        *,
        git_sha: str,
        training_data_window: str,
        auc: float,
        normalized_entropy: float,
        calibration_ratio: float,
        onnx_parity_diff: float,
        calibration_curve: dict | None = None,
        feature_columns: tuple[str, ...] | list[str] = (),
        registered_at: str | None = None,
    ) -> ModelVersion:
        """Copy an ONNX artifact (and its .calib.npz sidecar) into the registry.

        The version is immutable once registered. Metrics are validated for
        range, not recomputed: the registry records what evaluation measured,
        and the bench that registers a model is responsible for measuring it.
        """
        _validate_version(version)
        artifact_path = Path(artifact_path)
        if not artifact_path.is_file():
            raise FileNotFoundError(f"artifact not found: {artifact_path}")
        if not git_sha or not training_data_window:
            raise ValueError("git_sha and training_data_window are required lineage")
        if not 0.0 <= auc <= 1.0:
            raise ValueError("auc must be in [0, 1]")
        if normalized_entropy < 0 or calibration_ratio < 0 or onnx_parity_diff < 0:
            raise ValueError("normalized_entropy, calibration_ratio and onnx_parity_diff must be >= 0")

        sidecar = artifact_path.with_suffix(".calib.npz")
        if calibration_curve is None and sidecar.is_file():
            with np.load(sidecar) as calib:
                calibration_curve = {"x": calib["x"].tolist(), "y": calib["y"].tolist()}
        curve = _validate_curve(calibration_curve) if calibration_curve is not None else {"x": [0.0, 1.0], "y": [0.0, 1.0]}

        dest = self.versions_dir / version
        if dest.exists():
            raise FileExistsError(f"version {version!r} is already registered and immutable")

        self.versions_dir.mkdir(parents=True, exist_ok=True)
        # Build in a temp directory on the same filesystem, then rename, so a
        # crash cannot leave a half-registered version that looks complete.
        tmp = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=self.versions_dir))
        try:
            shutil.copyfile(artifact_path, tmp / "model.onnx")
            calibration_sha = None
            if sidecar.is_file():
                shutil.copyfile(sidecar, tmp / "model.calib.npz")
                calibration_sha = _sha256(tmp / "model.calib.npz")
            record = ModelVersion(
                version=version,
                git_sha=git_sha,
                training_data_window=training_data_window,
                auc=float(auc),
                normalized_entropy=float(normalized_entropy),
                calibration_ratio=float(calibration_ratio),
                onnx_parity_diff=float(onnx_parity_diff),
                artifact_sha256=_sha256(tmp / "model.onnx"),
                artifact_size_bytes=(tmp / "model.onnx").stat().st_size,
                calibration_curve=curve,
                calibration_sha256=calibration_sha,
                feature_columns=tuple(feature_columns),
                registered_at=registered_at or datetime.now(UTC).isoformat(),
            )
            (tmp / "metadata.json").write_text(json.dumps(record.to_dict(), indent=2) + "\n")
            os.rename(tmp, dest)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return record

    def list_versions(self) -> list[str]:
        if not self.versions_dir.is_dir():
            return []
        return sorted(p.name for p in self.versions_dir.iterdir() if (p / "metadata.json").is_file())

    def get(self, version: str) -> ModelVersion:
        _validate_version(version)
        metadata = self.versions_dir / version / "metadata.json"
        if not metadata.is_file():
            raise KeyError(f"version {version!r} is not registered")
        return ModelVersion.from_dict(json.loads(metadata.read_text()))

    def artifact_path(self, version: str, *, verify: bool = True) -> Path:
        """Path to a version's artifact, checksum-checked by default."""
        record = self.get(version)
        path = self.versions_dir / version / "model.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"artifact for version {version!r} is missing: {path}")
        if verify:
            if _sha256(path) != record.artifact_sha256:
                raise ValueError(f"artifact checksum mismatch for version {version!r}: {path}")
            if record.calibration_sha256 is not None:
                sidecar = self.versions_dir / version / "model.calib.npz"
                if not sidecar.is_file() or _sha256(sidecar) != record.calibration_sha256:
                    raise ValueError(f"calibration sidecar checksum mismatch for version {version!r}")
        return path

    # -- pointers ---------------------------------------------------------

    def pointers(self) -> dict:
        if not self.pointers_path.is_file():
            return {
                "champion": None,
                "candidate": None,
                "previous_champion": None,
                "deployment": {"mode": "champion_only", "canary_share": 0.0, "rollback_reason": None},
            }
        return json.loads(self.pointers_path.read_text())

    def _write_pointers(self, pointers: dict) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".pointers-", dir=self.root)
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(json.dumps(pointers, indent=2) + "\n")
            os.replace(tmp_name, self.pointers_path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return pointers

    def set_champion(self, version: str) -> dict:
        """Point serving at `version`, remembering the champion it replaces."""
        self.get(version)
        pointers = self.pointers()
        if pointers["champion"] != version:
            pointers["previous_champion"] = pointers["champion"]
            pointers["champion"] = version
        if pointers["candidate"] == version:
            pointers["candidate"] = None
            pointers["deployment"] = {"mode": "champion_only", "canary_share": 0.0, "rollback_reason": None}
        return self._write_pointers(pointers)

    def set_candidate(self, version: str | None) -> dict:
        """Set (or clear, with None) the candidate shadow/canary may route to."""
        pointers = self.pointers()
        if version is not None:
            self.get(version)
            if version == pointers["champion"]:
                raise ValueError("candidate must differ from the champion")
        pointers["candidate"] = version
        if version is None:
            pointers["deployment"] = {"mode": "champion_only", "canary_share": 0.0, "rollback_reason": None}
        return self._write_pointers(pointers)

    def promote_candidate(self) -> dict:
        """Candidate becomes champion; the old champion becomes the rollback target."""
        pointers = self.pointers()
        if not pointers["candidate"]:
            raise ValueError("no candidate to promote")
        pointers["previous_champion"] = pointers["champion"]
        pointers["champion"] = pointers["candidate"]
        pointers["candidate"] = None
        pointers["deployment"] = {"mode": "champion_only", "canary_share": 0.0, "rollback_reason": None}
        return self._write_pointers(pointers)

    def rollback_to_previous_champion(self, reason: str) -> dict:
        """Undo a promotion: previous champion serves again, bad version is kept
        registered (immutable history) but no pointer names it."""
        pointers = self.pointers()
        if not pointers["previous_champion"]:
            raise ValueError("no previous champion to roll back to")
        pointers["champion"], pointers["previous_champion"] = (
            pointers["previous_champion"],
            pointers["champion"],
        )
        pointers["candidate"] = None
        pointers["deployment"] = {"mode": "rolled_back", "canary_share": 0.0, "rollback_reason": reason}
        return self._write_pointers(pointers)

    def set_deployment(self, mode: str, canary_share: float = 0.0, rollback_reason: str | None = None) -> dict:
        """Persist the shadow/canary state serving restores on startup."""
        if mode not in DEPLOYMENT_MODES:
            raise ValueError(f"mode must be one of {DEPLOYMENT_MODES}")
        if mode == "canary" and not 0.0 < canary_share <= 1.0:
            raise ValueError("canary mode needs a share in (0, 1]")
        if mode != "canary" and canary_share != 0.0:
            raise ValueError("canary_share is only meaningful in canary mode")
        pointers = self.pointers()
        if mode in ("shadow", "canary") and not pointers["candidate"]:
            raise ValueError(f"{mode} mode needs a candidate version")
        pointers["deployment"] = {
            "mode": mode,
            "canary_share": float(canary_share),
            "rollback_reason": rollback_reason if mode == "rolled_back" else None,
        }
        return self._write_pointers(pointers)

    def deployment_state(self) -> dict:
        return dict(self.pointers()["deployment"])

    def resolve(self, role: str) -> tuple[ModelVersion, Path]:
        """(metadata, verified artifact path) for the champion or candidate."""
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        version = self.pointers()[role]
        if not version:
            raise ValueError(f"no {role} version is set in the registry")
        return self.get(version), self.artifact_path(version)
