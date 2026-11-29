"""Bounded geometry-only contact/insertion estimates for CAD classes 05 and 06.

This module never confirms physical connection. Connector locations and metric
scale are inferred/unvalidated. It consumes fresh poses; it does not repair,
snap, replace, or feed poses back into the detector or CAD viewer.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import math

import numpy as np
import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pair_05_06.yaml"


def load_pair_config(path: str | Path | None = None) -> dict:
    config = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    if config.get("pair_class_ids") != [4, 5]:
        raise ValueError("This estimator supports zero-based classes 4 and 5 only")
    for key in ("4", "5"):
        if key not in config.get("models", {}):
            raise ValueError("Pair geometry is missing a model")
    return config


def _unit(value) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-9:
        raise ValueError("Expected finite nonzero 3-vector")
    return vector / np.linalg.norm(vector)


def _frame(axis) -> np.ndarray:
    """Right-handed frame with supplied Z axis; arbitrary circular-interface roll."""
    z = _unit(axis)
    reference = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = _unit(np.cross(reference, z))
    return np.column_stack((x, np.cross(z, x), z))


def _transform(rotation, translation) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def nominal_mating_transform(config: dict | None = None, socket_id: str | None = None,
                             insertion_depth_m: float | None = None) -> np.ndarray:
    """Return candidate model06 -> model05 transform, not a physical seating claim."""
    config = config or load_pair_config()
    pin = config["models"]["4"]["connector"]
    candidate = config["mating_candidate"]
    socket_id = socket_id or candidate["nominal_socket_connector"]
    socket = next((item for item in config["models"]["5"]["connectors"] if item["id"] == socket_id), None)
    if socket is None:
        raise ValueError(f"Unknown socket connector: {socket_id}")
    depth = float(candidate["insertion_depth_m"] if insertion_depth_m is None else insertion_depth_m)
    if not np.isfinite(depth):
        raise ValueError("Insertion depth must be finite")
    axis = _unit(pin["axis_model"])
    rotation = _frame(axis) @ _frame(socket["inward_axis_model"]).T
    translation = np.asarray(pin["origin_model_m"]) - axis * depth - rotation @ np.asarray(socket["origin_model_m"])
    return _transform(rotation, translation)


def _rigid_pose(value) -> np.ndarray | None:
    try:
        pose = np.asarray(value, dtype=float)
    except (ValueError, TypeError):
        return None
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or pose[2, 3] <= 0:
        return None
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
        return None
    return pose


class PairAssemblyEstimator:
    """Estimate aligned mating contact/insertion from fresh poses over time.

    ``update(tracks, now)`` accepts PoseTracker-style dictionaries, zero-based
    class IDs 4/5, and monotonic seconds. It returns only JSON-serializable data.
    Held/missing/pending/ambiguous inputs reset confirmation immediately. IDs are
    used to reset temporal evidence, never treated as proof of physical identity.
    The user-defined demo accepts aligned connector contact without full seating;
    arbitrary body contact and overlapping image boxes do not satisfy the rule.
    """

    def __init__(self, config_path: str | Path | None = None):
        self.config = load_pair_config(config_path)
        self.thresholds = self.config["thresholds"]
        self.mating_transform = nominal_mating_transform(self.config)
        self.reset()

    def reset(self) -> None:
        self._last_now: float | None = None
        self._since: float | None = None
        self._hits = 0
        self._pair_ids: tuple[int, int] | None = None

    def _clear_confirmation(self) -> None:
        self._since = None
        self._hits = 0

    def _result(self, state: str, reason: str, metrics: dict | None = None,
                progress: float = 0.0) -> dict:
        return {
            "state": state, "estimated": True, "physical_connection_confirmed": False,
            "reason": reason, "metrics": metrics or {},
            "pair_class_ids": [4, 5],
            "pair_track_ids": list(self._pair_ids) if self._pair_ids is not None else [],
            "confirmation_progress": float(progress), "confirmation_samples": self._hits,
            "geometry_status": self.config["status"],
            "connection_rule_id": self.config["operational_definition"]["id"],
            "physical_scale_verified": bool(self.config["physical_scale_verified"]),
            "pose_adjustment_applied": False,
        }

    def _unknown(self, reason: str) -> dict:
        self._clear_confirmation()
        self._pair_ids = None
        return self._result("unknown", reason)

    def _fresh_pose(self, item: dict) -> tuple[np.ndarray | None, str]:
        if any(bool(item.get(key, False)) for key in ("detection_held", "pose_held", "pose_pending")):
            return None, "held_or_pending_pose"
        try:
            age = float(item["pose_age_s"])
            confidence = float(item.get("confidence", item.get("class_confidence", 0.0)))
            track_id = int(item["track_id"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None, "missing_freshness_or_track_metadata"
        if (not np.isfinite(age) or age < 0 or age > float(self.thresholds["max_pose_age_s"])):
            return None, "stale_pose"
        if not np.isfinite(confidence) or confidence < float(self.thresholds["min_class_confidence"]):
            return None, "low_class_confidence"
        if track_id < 1:
            return None, "invalid_track_id"
        pose = _rigid_pose(item.get("pose"))
        return pose, "ok" if pose is not None else "invalid_or_missing_pose"

    def _measure(self, pin_pose: np.ndarray, socket_pose: np.ndarray) -> list[dict]:
        pin = self.config["models"]["4"]["connector"]
        tip = pin_pose[:3, :3] @ np.asarray(pin["origin_model_m"]) + pin_pose[:3, 3]
        pin_axis = pin_pose[:3, :3] @ _unit(pin["axis_model"])
        measurements = []
        for socket in self.config["models"]["5"]["connectors"]:
            entry = socket_pose[:3, :3] @ np.asarray(socket["origin_model_m"]) + socket_pose[:3, 3]
            inward = socket_pose[:3, :3] @ _unit(socket["inward_axis_model"])
            cosine = float(np.clip(pin_axis @ inward, -1.0, 1.0))
            delta = tip - entry
            depth = float(delta @ inward)
            radial_tip = float(np.linalg.norm(delta - depth * inward))
            # Check shaft center at the entry plane as well as the tip. A tilted
            # pin whose tip touches the axis does not count as coaxial insertion.
            if cosine > 0.05:
                at_entry = delta - pin_axis * (depth / cosine)
                radial_entry = float(np.linalg.norm(at_entry))
            else:
                radial_entry = float(np.linalg.norm(delta))
            measurements.append({
                "pin_connector": pin["id"], "socket_connector": socket["id"],
                "axis_angle_deg": float(math.degrees(math.acos(cosine))),
                "radial_error_m": max(radial_tip, radial_entry),
                "radial_tip_error_m": radial_tip, "radial_entry_error_m": radial_entry,
                "insertion_depth_m": depth,
                "pin_tip_camera_m": tip.tolist(), "socket_entry_camera_m": entry.tolist(),
                "pin_axis_camera": pin_axis.tolist(), "socket_inward_axis_camera": inward.tolist(),
            })
        return measurements

    def _within(self, metrics: dict, prefix: str) -> bool:
        t = self.thresholds
        return (metrics["axis_angle_deg"] <= float(t[f"{prefix}_axis_angle_deg"])
                and metrics["radial_error_m"] <= float(t[f"{prefix}_radial_error_m"])
                and float(t[f"{prefix}_depth_min_m"]) <= metrics["insertion_depth_m"]
                <= float(t[f"{prefix}_depth_max_m"]))

    def update(self, tracks: list[dict], now: float) -> dict:
        try:
            now = float(now)
        except (TypeError, ValueError):
            return self._unknown("invalid_timestamp")
        if not np.isfinite(now):
            return self._unknown("invalid_timestamp")
        if self._last_now is not None and now <= self._last_now:
            # Duplicate timestamps are not independent temporal evidence.
            return self._unknown("non_increasing_timestamp")
        if self._last_now is not None and now - self._last_now > float(self.thresholds["max_sample_gap_s"]):
            self._clear_confirmation()
        self._last_now = now
        selected = {}
        for cls in (4, 5):
            matches = [item for item in tracks if item.get("class_id") == cls]
            if len(matches) != 1:
                return self._unknown("missing_pair_member" if not matches else "ambiguous_duplicate_class")
            selected[cls] = matches[0]
        poses = {}
        for cls, item in selected.items():
            poses[cls], reason = self._fresh_pose(item)
            if poses[cls] is None:
                return self._unknown(f"class_{cls + 1:02d}:{reason}")
        pair_ids = tuple(int(selected[cls]["track_id"]) for cls in (4, 5))
        if pair_ids[0] == pair_ids[1]:
            return self._unknown("duplicate_track_id")
        if pair_ids != self._pair_ids:
            self._clear_confirmation()
        self._pair_ids = pair_ids
        measurements = self._measure(poses[4], poses[5])
        connected = [item for item in measurements if self._within(item, "connected")]
        candidates = [item for item in measurements if self._within(item, "candidate")]
        t = self.thresholds
        def score(item):
            depth_error = abs(item["insertion_depth_m"] - self.config["mating_candidate"]["insertion_depth_m"])
            return (item["axis_angle_deg"] / float(t["candidate_axis_angle_deg"])
                    + item["radial_error_m"] / float(t["candidate_radial_error_m"])
                    + depth_error / 0.002)
        best = min(connected or candidates or measurements, key=score)
        if not connected:
            self._clear_confirmation()
            return self._result("candidate" if candidates else "separated",
                                "near_mating_geometry" if candidates else "outside_mating_geometry", best)
        if self._since is None:
            self._since = now
        self._hits += 1
        elapsed = now - self._since
        progress = min(1.0, elapsed / float(t["confirmation_duration_s"]),
                       self._hits / int(t["confirmation_min_samples"]))
        confirmed = elapsed >= float(t["confirmation_duration_s"]) and self._hits >= int(t["confirmation_min_samples"])
        return self._result("estimated_connected" if confirmed else "candidate",
                            "sustained_aligned_contact_or_insertion_estimate" if confirmed else "mating_confirmation_pending", best, progress)


@lru_cache(maxsize=1)
def _demo_config() -> dict:
    return load_pair_config()


@lru_cache(maxsize=1)
def _demo_vertices() -> tuple[np.ndarray, np.ndarray]:
    # The simulation frames the actual meshes, not their potentially offset
    # model origins. Cached geometry is never involved in camera pose inference.
    import trimesh
    config = _demo_config()
    root = DEFAULT_CONFIG.parents[1]
    return tuple(np.unique(trimesh.load_mesh(root / config["models"][str(cls)]["mesh"],
                                             process=False).vertices, axis=0)
                 * float(config["mesh_unit_to_meter"]) for cls in (4, 5))


def demo_tracks(t_s: float) -> tuple[list[dict], str]:
    """Synthetic known-truth animation for UI/replay, NEVER webcam estimates.

    Loop: separated -> approach -> insert -> rotate together -> withdraw.
    Poses use inherited CAD metric scale and fit a 640x480, focal~700px view.
    """
    config = _demo_config()
    t = float(t_s) % 22.0
    if t < 3:
        depth, stage = -0.002, "分离"
    elif t < 6:
        depth, stage = -0.002 * (1 - (t - 3) / 3), "靠近孔口"
    elif t < 9:
        depth, stage = 0.0018 * (t - 6) / 3, "插入"
    elif t < 16:
        depth, stage = 0.0018, "插入后共同旋转"
    elif t < 19:
        depth, stage = 0.0018 - 0.0038 * (t - 16) / 3, "拔出"
    else:
        depth, stage = -0.002, "分离"
    pin = config["models"]["4"]["connector"]
    camera_axis = _unit([0.92, -0.08, 0.38])
    rotation = _frame(camera_axis) @ _frame(pin["axis_model"]).T
    if 9 <= t < 16:
        angle = math.radians(22) * math.sin((t - 9) / 7 * 2 * math.pi)
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rotation
    tip_camera = np.array([-0.00035, 0.0001, 0.0109])
    pose05 = _transform(rotation, tip_camera - rotation @ np.asarray(pin["origin_model_m"]))
    pose06 = pose05 @ nominal_mating_transform(config, insertion_depth_m=depth)
    poses = (pose05, pose06)
    world = np.vstack([vertices @ pose[:3, :3].T + pose[:3, 3]
                       for vertices, pose in zip(_demo_vertices(), poses)])
    shift = -(world[:, :2].min(axis=0) + world[:, :2].max(axis=0)) / 2
    world[:, :2] += shift
    # Refine perspective centering; common translation preserves all relative
    # connector geometry. At focal=700px the full loop keeps a 40px margin.
    for _ in range(3):
        normalized = world[:, :2] / world[:, 2, None]
        correction = -(normalized.min(axis=0) + normalized.max(axis=0)) / 2 * np.median(world[:, 2])
        shift += correction
        world[:, :2] += correction
    for pose in poses:
        pose[:2, 3] += shift
    tracks = [{
        "class_id": cls, "track_id": index + 1, "confidence": 1.0, "pose": pose,
        "detection_held": False, "pose_held": False, "pose_pending": False,
        "pose_age_s": 0.0, "reason": "synthetic_known_truth", "source": "synthetic_known_truth",
    } for index, (cls, pose) in enumerate(((4, pose05), (5, pose06)))]
    return tracks, stage
