"""Small CPU-only temporal filter for webcam CAD observations.

``pose`` is a 4x4 model-to-camera transform, with translations in metres.
Only confirmed tracks are returned. A missing current mask is always ``None``;
held poses carry both an explicit flag and an age in seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import cv2
import numpy as np


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    overlap = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(overlap))
    union = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection)
    return intersection / union if union > 0 else 0.0


def _rotation_degrees(a: np.ndarray, b: np.ndarray) -> float:
    vector, _ = cv2.Rodrigues(a[:3, :3].T @ b[:3, :3])
    return float(np.rad2deg(np.linalg.norm(vector)))


def _smooth_pose(previous: np.ndarray, current: np.ndarray, alpha: float) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    delta, _ = cv2.Rodrigues(previous[:3, :3].T @ current[:3, :3])
    step, _ = cv2.Rodrigues(alpha * delta)
    result[:3, :3] = previous[:3, :3] @ step
    result[:3, 3] = (1.0 - alpha) * previous[:3, 3] + alpha * current[:3, 3]
    return result


def _valid_pose(value: object) -> np.ndarray | None:
    if value is None:
        return None
    try:
        pose = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError):
        return None
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or pose[2, 3] <= 0:
        return None
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
        return None
    return pose.copy()


@dataclass
class _Track:
    track_id: int
    class_id: int
    box: np.ndarray
    match_box: np.ndarray
    metadata: dict
    last_seen: float
    hits: int = 0
    confirmed: bool = False
    misses: int = 0
    switch_class: int | None = None
    switch_hits: int = 0
    pose: np.ndarray | None = None
    pose_time: float | None = None
    pose_fit_error: float | None = None
    jump_candidates: list[np.ndarray] = field(default_factory=list)
    accepted_pose: bool = False
    mask: np.ndarray | None = None
    reason: str = ""


class PoseTracker:
    """Track detections by geometry and stabilize labels and rigid poses.

    New tracks need ``confirm_hits`` consecutive same-class detections above
    ``start_conf``. Existing tracks accept lower-confidence observations supplied
    by the caller; a label change needs ``class_switch_hits`` confident frames.
    Large pose jumps need three mutually consistent frames. Stale transforms
    expire after 0.18 s and cannot obstruct later pose reacquisition.
    """

    POSE_HOLD_S = 0.18
    DETECTION_HOLD_S = 0.25
    DETECTION_HOLD_FRAMES = 3
    MATCH_RETENTION_S = 1.0
    MATCH_IOU = 0.20
    BOX_ALPHA = 0.45
    POSE_ALPHA = 0.35

    def __init__(self, start_conf: float = 0.50, confirm_hits: int = 3,
                 class_switch_hits: int = 5) -> None:
        if not 0.0 <= start_conf <= 1.0 or confirm_hits < 1 or class_switch_hits < 1:
            raise ValueError("Confidence must be in [0, 1] and confirmation counts positive")
        self.start_conf = float(start_conf)
        self.confirm_hits = int(confirm_hits)
        self.class_switch_hits = int(class_switch_hits)
        self.reset()

    def reset(self) -> None:
        """Discard all history after changing the ROI or detection threshold."""
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._last_now: float | None = None

    def _clear_pose(self, track: _Track, *, clear_candidates: bool = True) -> None:
        track.pose = None
        track.pose_time = None
        track.pose_fit_error = None
        if clear_candidates:
            track.jump_candidates.clear()

    def _update_pose(self, track: _Track, observation: dict, now: float) -> None:
        current = _valid_pose(observation.get("pose"))
        track.accepted_pose = False
        if current is None:
            track.jump_candidates.clear()
            if observation.get("pose") is not None:
                track.reason = "invalid rigid pose"
            return
        previous = track.pose
        big_jump = bool(track.jump_candidates)
        if previous is not None:
            depth = max(float(previous[2, 3]), 1e-6)
            big_jump = (_rotation_degrees(previous, current) > 50.0
                        or np.linalg.norm(current[:3, 3] - previous[:3, 3]) > 0.35 * depth)
        if big_jump:
            consistent = all(
                _rotation_degrees(candidate, current) <= 20.0
                and np.linalg.norm(candidate[:3, 3] - current[:3, 3])
                <= 0.12 * max(float(candidate[2, 3]), 1e-6)
                for candidate in track.jump_candidates
            )
            if not consistent:
                track.jump_candidates.clear()
            track.jump_candidates.append(current)
            if len(track.jump_candidates) < 3:
                track.reason = f"pose jump pending ({len(track.jump_candidates)}/3)"
                return
            # A confirmed step is adopted directly; interpolating it would
            # repeatedly classify the same real movement as a new jump.
            previous = None
        track.pose = current if previous is None else _smooth_pose(previous, current, self.POSE_ALPHA)
        track.pose_time = now
        track.pose_fit_error = observation.get("fit_error")
        track.jump_candidates.clear()
        track.accepted_pose = True

    def _observe(self, track: _Track, observation: dict, now: float) -> None:
        box = observation["box"]
        track.box = (1 - self.BOX_ALPHA) * track.box + self.BOX_ALPHA * box
        track.match_box = box.copy()
        track.last_seen = now
        track.misses = 0
        track.mask = observation.get("mask")
        track.reason = str(observation.get("reason", ""))
        class_id = int(observation["class_id"])
        confident = float(observation["confidence"]) >= self.start_conf
        if not track.confirmed:
            if class_id != track.class_id:
                track.class_id = class_id
                track.hits = 0
                self._clear_pose(track)
            track.hits = track.hits + 1 if confident else 0
            track.confirmed = track.hits >= self.confirm_hits
        elif class_id != track.class_id:
            if confident:
                track.switch_hits = track.switch_hits + 1 if track.switch_class == class_id else 1
                track.switch_class = class_id
            else:
                track.switch_class = None
                track.switch_hits = 0
            track.jump_candidates.clear()
            if track.switch_hits < self.class_switch_hits:
                track.reason = f"class change pending ({track.switch_hits}/{self.class_switch_hits})"
                return
            track.class_id = class_id
            self._clear_pose(track)
        track.switch_class = None
        track.switch_hits = 0
        track.metadata = dict(observation)
        self._update_pose(track, observation, now)

    def update(self, observations: list[dict], now: float | None = None) -> list[dict]:
        """Advance one frame; ``now`` is monotonic seconds (injectable in tests)."""
        now = time.monotonic() if now is None else float(now)
        if not np.isfinite(now) or (self._last_now is not None and now < self._last_now):
            raise ValueError("now must be finite and monotonic")
        self._last_now = now
        prepared = []
        for observation in observations:
            observation = dict(observation)
            box = np.asarray(observation["box"], dtype=np.float64)
            if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                continue
            if not np.isfinite(float(observation["confidence"])):
                continue
            observation["box"] = box.copy()
            prepared.append(observation)

        # Matching survives slow inference frames independently of the much
        # shorter time during which a missing detection may remain drawable.
        self._tracks = [t for t in self._tracks if now - t.last_seen <= self.MATCH_RETENTION_S]
        for track in self._tracks:
            track.accepted_pose = False
            if track.pose_time is not None and now - track.pose_time > self.POSE_HOLD_S:
                # Expiry removes the drawable pose, but must not bypass an
                # already pending jump's three-frame gate at low frame rates.
                self._clear_pose(track, clear_candidates=False)

        pairs = sorted(
            ((-_iou(t.match_box, obs["box"]), t.track_id, i)
             for t in self._tracks for i, obs in enumerate(prepared)
             if _iou(t.match_box, obs["box"]) >= self.MATCH_IOU),
        )
        used_tracks: set[int] = set()
        used_observations: set[int] = set()
        by_id = {t.track_id: t for t in self._tracks}
        for _, track_id, index in pairs:
            if track_id in used_tracks or index in used_observations:
                continue
            used_tracks.add(track_id)
            used_observations.add(index)
            self._observe(by_id[track_id], prepared[index], now)
        for track in self._tracks:
            if track.track_id not in used_tracks:
                track.misses += 1
                track.hits = 0
                track.mask = None
                track.switch_class = None
                track.switch_hits = 0
                track.jump_candidates.clear()
                track.reason = "detection temporarily lost"
        self._tracks = [t for t in self._tracks if t.misses <= self.DETECTION_HOLD_FRAMES]

        # Geometric ordering makes initial IDs independent of detector ordering.
        unmatched = sorted(
            (i for i in range(len(prepared)) if i not in used_observations),
            key=lambda i: tuple(prepared[i]["box"]),
        )
        for index in unmatched:
            observation = prepared[index]
            if float(observation["confidence"]) < self.start_conf:
                continue
            track = _Track(self._next_id, int(observation["class_id"]),
                           observation["box"].copy(), observation["box"].copy(), {}, now)
            self._next_id += 1
            self._observe(track, observation, now)
            self._tracks.append(track)

        visible = []
        for track in self._tracks:
            if not track.confirmed or now - track.last_seen > self.DETECTION_HOLD_S:
                continue
            result = dict(track.metadata)
            result.update(
                box=track.box.copy(), class_id=track.class_id, track_id=track.track_id,
                mask=track.mask, pose=None if track.pose is None else track.pose.copy(),
                fit_error=track.pose_fit_error if track.pose is not None else None,
                reason=track.reason, detection_held=track.misses > 0,
                pose_held=track.pose is not None and not track.accepted_pose,
                pose_age_s=None if track.pose_time is None else max(0.0, now - track.pose_time),
                pose_pending=bool(track.jump_candidates or track.switch_hits),
            )
            visible.append(result)
        return sorted(visible, key=lambda item: item["track_id"])
