"""Encode exact placement geometry and load an active-bank attention residual."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


FORMAT = "qtris-active-geometry-residual-v1"
FEATURES = (
    "max_height",
    "total_height",
    "roughness",
    "enclosed_holes",
    "max_column_occlusion",
    "total_column_occlusion",
    "cleared_rows",
    "perfect_clear",
    "productive_attack",
    "productive_combo_uplift",
    "bank_increment",
    "height_under_height_pressure",
    "holes_under_height_pressure",
    "productive_attack_with_mature_bank",
    "roughness_without_visible_t",
)
_HEIGHT = np.arange(40, 0, -1)[:, None]


def board_height(board):
    return (board * _HEIGHT).max(axis=(-2, -1))


def geometry_features(
    root_height, after, cost, bank, combo, post_bank, clears, attack, pieces
):
    """Encode the fitted feature contract for exact zero-pending successors."""
    height = (after * _HEIGHT).max(axis=1)
    max_height, total_height = height.max(axis=1), height.sum(axis=1)
    roughness = np.abs(np.diff(height, axis=1)).sum(axis=1)
    occlusion = height - after.sum(axis=1)
    holes = (cost - total_height - 2 * roughness) / 8
    combo = np.maximum(combo, 0)
    productive = np.where(post_bank > bank, attack, 0).astype(np.int64)
    base = (4 * productive + 3 + combo) // (4 + combo)
    zero_base = (
        (bank < 0) & (clears == 1) & (productive == np.floor(np.log1p(1.25 * combo)))
    )
    base[zero_base] = 0
    height_pressure = np.maximum(root_height - 10, 0) / 10
    mature_bank = np.clip(bank / 10, 0, 1)
    no_visible_t = ~(pieces == 6).any(axis=1)
    return np.column_stack(
        (
            max_height,
            total_height,
            roughness,
            holes,
            occlusion.max(axis=1),
            occlusion.sum(axis=1),
            clears,
            (clears > 0) & (total_height == 0),
            productive,
            productive - base,
            post_bank > bank,
            max_height * height_pressure,
            holes * height_pressure,
            productive * mature_bank,
            roughness * no_visible_t,
        )
    ).astype(np.float32)


def position_geometry(position):
    """Encode zero-pending candidates in controller key order."""
    candidates = position.candidates
    observation = position.observation
    return geometry_features(
        board_height(position.features.board),
        np.stack([candidate.pre_push_board for candidate in candidates]),
        np.asarray([candidate.board_cost for candidate in candidates]),
        observation.b2b,
        observation.combo,
        np.asarray([candidate.b2b_bounds[0] for candidate in candidates]),
        np.asarray([int(candidate.after.scalars[5]) for candidate in candidates]),
        np.asarray([candidate.attack_bounds[0] for candidate in candidates]),
        np.stack([candidate.after.pieces for candidate in candidates]),
    )


def _sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def checkpoint_hashes(prefix):
    """Hash the resolved placement model files and objective profile."""
    prefix = Path(prefix)
    name = prefix.name
    data = sorted(prefix.parent.glob(f"{name}.data-*"))
    if not data:
        raise FileNotFoundError(f"No placement model data for {prefix}")
    paths = [Path(f"{prefix}.index"), *data, Path(f"{prefix}.objective.json")]
    return {path.name: _sha256(path) for path in paths}


@dataclass(frozen=True)
class GeometryResidual:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def load(cls, bundle, checkpoint):
        """Validate the residual bundle against the resolved attention checkpoint."""
        directory = Path(bundle)
        manifest = json.loads((directory / "geometry.json").read_text())
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise ValueError("Unrecognized geometry residual manifest")
        payload = directory / "geometry.npz"
        if _sha256(payload) != manifest.get("payload_sha256"):
            raise ValueError("Geometry residual payload hash mismatch")
        if checkpoint_hashes(checkpoint) != manifest.get("checkpoint_sha256"):
            raise ValueError("Geometry residual was fitted to a different checkpoint")
        with np.load(payload, allow_pickle=False) as source:
            if tuple(source["features"].tolist()) != FEATURES:
                raise ValueError("Unrecognized geometry feature contract")
            center, scale, weights = (
                source[name] for name in ("center", "scale", "weights")
            )
            metadata = json.loads(source["metadata"].item())
        if any(
            array.shape != (len(FEATURES),)
            or array.dtype != np.float64
            or not np.isfinite(array).all()
            for array in (center, scale, weights)
        ) or np.any(scale <= 0):
            raise ValueError("Invalid geometry coefficients or normalization")
        if (
            not isinstance(metadata, dict)
            or metadata.get("active_only") is not True
            or not isinstance(config := metadata.get("config"), dict)
            or config.get("active_only") is not True
            or not isinstance(config.get("checkpoint"), str)
            or config["checkpoint"] != manifest.get("source_checkpoint")
        ):
            raise ValueError(
                "Geometry residual provenance disagrees with its fit metadata"
            )
        for array in (center, scale, weights):
            array.setflags(write=False)
        return cls(center, scale, weights)

    def adjust(self, position, logits):
        """Add the fitted residual on complete zero-pending active-bank roots."""
        if (
            not position.coverage_complete
            or not position.features.known.all()
            or position.observation.pending
            or position.observation.b2b < 0
            or not position.candidates
            or logits.shape != (len(position.candidates),)
        ):
            return logits
        normalized = np.clip(
            (position_geometry(position) - self.center) / self.scale, -5, 5
        )
        return logits + normalized @ self.weights
