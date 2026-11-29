"""Native 05/06 demonstration canvas with actual metric CAD triangle rendering.

The software painter sorts all triangles from both meshes by camera depth. It
preserves mesh holes and the original model frame; it does not substitute boxes,
recenter models, or apply display-only pose adjustments. Camera coordinates are
OpenCV x-right/y-down/z-forward. Mesh vertices and pose translations are metres.
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CLASS_COLORS = {4: (230, 214, 54), 5: (73, 169, 255)}  # BGR: cyan / orange
CANVAS_SIZE = (1600, 900)
BACKGROUND = (35, 24, 16)
STATE_LABELS = {
    "unknown": "等待有效双目标位姿",
    "separated": "分离 / 尚未对齐",
    "candidate": "接近插合 · 连续确认中",
    "estimated_connected": "扣合 / 插合（几何估计）",
}


@lru_cache(maxsize=12)
def _font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
        path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=256)
def _text_sprite(value: str, size: int, color: tuple) -> tuple[Image.Image, int, int]:
    """Cache static Chinese labels instead of rasterizing them every video frame."""
    font = _font(size)
    left, top, right, bottom = font.getbbox(value)
    sprite = Image.new("RGBA", (max(1, right - left), max(1, bottom - top)))
    ImageDraw.Draw(sprite).text((-left, -top), value, font=font, fill=(*color, 255))
    return sprite, left, top


@lru_cache(maxsize=512)
def _fit_text(value: str, size: int, width: int) -> str:
    font = _font(size)
    while value and font.getlength(value) > width:
        value = value[:-2] + "…" if len(value) > 2 else ""
    return value


def _pose(track: dict) -> np.ndarray | None:
    value = track.get("pose")
    if value is None:
        return None
    try:
        pose = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or pose[2, 3] <= 0
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-3)):
        return None
    return pose


def _held(track: dict) -> bool:
    return bool(track.get("pose_held") or track.get("detection_held")
                or track.get("pose_status") in {"held", "stale"})


def _project(points: np.ndarray, pose: np.ndarray, matrix: np.ndarray) -> np.ndarray | None:
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    if not np.isfinite(camera).all() or np.any(camera[:, 2] <= 1e-6):
        return None
    homogeneous = camera @ matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def _letterbox(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    scale = min(width / image.shape[1], height / image.shape[0])
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    fitted = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x, y = (width - size[0]) // 2, (height - size[1]) // 2
    output = np.full((height, width, 3), (25, 19, 13), dtype=np.uint8)
    output[y:y + size[1], x:x + size[0]] = fitted
    return output, (x, y, size[0], size[1])


class PairSceneRenderer:
    """Compose a 1600x900 BGR canvas without accessing a camera or opening windows.

    ``meshes`` maps zero-based IDs 4/5 to metric ``trimesh.Trimesh`` objects or
    ``(vertices, faces)`` tuples. Tracks use the CAD runtime/tracker dictionaries.
    ``info`` accepts mode, fps, calibrated, stage_zh, roi_xyxy and instructions.
    ``assembly`` accepts state, reason, metrics, confirmation_progress and estimated.
    """

    def __init__(self, meshes: dict) -> None:
        self.meshes: dict[int, dict] = {}
        for class_id, mesh in meshes.items():
            if int(class_id) not in CLASS_COLORS:
                continue
            vertices, faces = (mesh.vertices, mesh.faces) if hasattr(mesh, "vertices") else mesh
            vertices = np.asarray(vertices, dtype=np.float64)
            faces = np.asarray(faces, dtype=np.int32)
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                    or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                    or not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices)):
                raise ValueError(f"Invalid CAD geometry for class {class_id}")
            triangles = vertices[faces]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
            # STL vertices are duplicated per face. Weld indices only for topology
            # validation; retain the supplied vertices unchanged for rendering.
            _, welded = np.unique(vertices, axis=0, return_inverse=True)
            indexed = welded[faces]
            edges = np.concatenate((indexed[:, [0, 1]], indexed[:, [1, 2]], indexed[:, [2, 0]]))
            _, edge_ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
            directions = np.bincount(edge_ids, weights=np.sign(edges[:, 1] - edges[:, 0]))
            volume = float(np.sum(triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2])) / 6)
            closed = bool(np.all(counts == 2) and np.all(directions == 0) and abs(volume) > 1e-18)
            self.meshes[int(class_id)] = {"vertices": vertices.copy(), "faces": faces.copy(),
                                         "normals": normals, "span": float(np.ptp(vertices, axis=0).max()),
                                         "cull_backfaces": closed, "normal_sign": 1 if volume >= 0 else -1}
        if not self.meshes:
            raise ValueError("Provide at least one actual 05/06 CAD mesh (class IDs 4/5)")
        self.last_render_stats = {}
        self.last_letterboxes: dict[str, tuple[int, int, int, int]] = {}
        self._cached_key = None
        self._cached_base = None

    def render_virtual(self, poses: list[dict] | dict[int, np.ndarray], K: np.ndarray,
                       width: int, height: int, *, background: tuple[int, int, int] = BACKGROUND,
                       colors: dict[int, tuple[int, int, int]] | None = None,
                       grid: bool = True, draw_axes: bool = False) -> np.ndarray:
        """Render actual triangle surfaces at exactly K's original image resolution.

        Optional colors/background are BGR. ``poses`` may be full track records or
        a class-ID -> 4x4 transform mapping. Held tracks are muted and counted;
        the main compositor always labels them explicitly. No previous frame is
        retained. The depth-sorted painter is approximate for intersecting faces.
        """
        start = perf_counter()
        matrix = np.asarray(K, dtype=np.float64)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0
                or matrix[1, 1] <= 0 or not np.allclose(matrix[2], [0, 0, 1])
                or width < 1 or height < 1):
            raise ValueError("Expected valid OpenCV intrinsics and positive image dimensions")
        tracks = [{"class_id": key, "pose": value} for key, value in poses.items()] if isinstance(poses, dict) else poses
        key_tracks = []
        for track in tracks:
            pose = _pose(track)
            key_tracks.append((int(track.get("class_id", -1)), _held(track), pose.tobytes() if pose is not None else None))
        key = (matrix.tobytes(), width, height, tuple(background), bool(grid),
               tuple(sorted((int(k), tuple(v)) for k, v in (colors or CLASS_COLORS).items())), tuple(key_tracks))
        if key == self._cached_key:
            canvas = self._cached_base.copy()
            if draw_axes:
                for track in self._cached_drawn_tracks:
                    self._draw_axes(canvas, track, matrix)
            self.last_render_stats = {**self._cached_stats, "render_ms": (perf_counter() - start) * 1000,
                                      "reused_same_pose_scene": True}
            return canvas
        canvas = np.full((height, width, 3), background, dtype=np.uint8)
        if grid:
            grid_color = tuple(min(255, int(value) + 9) for value in background)
            for x in range(0, width, max(24, width // 12)):
                cv2.line(canvas, (x, 0), (x, height - 1), grid_color, 1)
            for y in range(0, height, max(24, width // 12)):
                cv2.line(canvas, (0, y), (width - 1, y), grid_color, 1)
            center = (int(round(matrix[0, 2])), int(round(matrix[1, 2])))
            cv2.drawMarker(canvas, center, tuple(v + 20 for v in background), cv2.MARKER_CROSS, 16, 1)
        polygons, depths, shades = [], [], []
        drawn_tracks = []
        light = np.array([-.4, -.55, -1.0])
        light /= np.linalg.norm(light)
        for track in tracks:
            class_id = int(track.get("class_id", -1))
            pose = _pose(track)
            if pose is None or class_id not in self.meshes:
                continue
            mesh = self.meshes[class_id]
            camera = mesh["vertices"] @ pose[:3, :3].T + pose[:3, 3]
            if np.any(camera[:, 2] <= 1e-6):
                continue
            homogeneous = camera @ matrix.T
            pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
            triangles = pixels[mesh["faces"]]
            minimum, maximum = triangles.min(axis=1), triangles.max(axis=1)
            visible = ((maximum[:, 0] >= 0) & (maximum[:, 1] >= 0)
                       & (minimum[:, 0] < width) & (minimum[:, 1] < height))
            normals = mesh["normals"] @ pose[:3, :3].T
            if mesh["cull_backfaces"]:
                centers = camera[mesh["faces"]].mean(axis=1)
                visible &= (np.sum(normals * centers, axis=1) * mesh["normal_sign"]) < 0
            if not np.any(visible):
                continue
            # Two-sided lighting also handles STL files with imperfect winding.
            diffuse = np.abs(normals @ light)
            intensity = .36 + .64 * diffuse
            base = np.array((colors or CLASS_COLORS).get(class_id, CLASS_COLORS[class_id]), dtype=np.float64)
            if _held(track):
                base = .25 * base + .75 * np.array([135., 135., 135.])
                intensity *= .65
            face_colors = np.clip(intensity[:, None] * base, 0, 255).astype(np.uint8)
            polygons.append(np.rint(np.clip(triangles[visible], -100000, 100000)).astype(np.int32))
            depths.append(camera[mesh["faces"]][visible, :, 2].mean(axis=1))
            shades.append(face_colors[visible])
            drawn_tracks.append(track)
        face_count = 0
        if polygons:
            polygons = np.concatenate(polygons)
            depths = np.concatenate(depths)
            shades = np.concatenate(shades)
            order = np.argsort(-depths, kind="stable")
            for polygon, color in zip(polygons[order], shades[order].tolist()):
                cv2.fillConvexPoly(canvas, polygon, color, lineType=cv2.LINE_8)
            face_count = len(polygons)
        self._cached_key = key
        self._cached_base = canvas.copy()
        self._cached_drawn_tracks = drawn_tracks
        self._cached_stats = {"objects_drawn": len(drawn_tracks), "faces_drawn": face_count,
                              "held_objects": sum(_held(track) for track in drawn_tracks)}
        if draw_axes:
            for track in drawn_tracks:
                self._draw_axes(canvas, track, matrix)
        self.last_render_stats = {**self._cached_stats, "render_ms": (perf_counter() - start) * 1000,
                                  "reused_same_pose_scene": False}
        return canvas

    def _draw_axes(self, canvas: np.ndarray, track: dict, matrix: np.ndarray) -> None:
        pose = _pose(track)
        mesh = self.meshes.get(int(track.get("class_id", -1)))
        if pose is None or mesh is None:
            return
        length = mesh["span"] * .30
        pixels = _project(np.vstack([np.zeros(3), np.eye(3) * length]), pose, matrix)
        if pixels is None:
            return
        pixels = np.rint(np.clip(pixels, -100000, 100000)).astype(int)
        for axis, (color, name) in enumerate((((80, 90, 255), "X"), ((100, 230, 110), "Y"),
                                             ((255, 180, 100), "Z")), start=1):
            color = (145, 145, 145) if _held(track) else color
            cv2.arrowedLine(canvas, tuple(pixels[0]), tuple(pixels[axis]), color, 1, cv2.LINE_AA, tipLength=.18)
            cv2.putText(canvas, name, tuple(pixels[axis] + 3), cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1, cv2.LINE_AA)

    def render(self, frame_bgr: np.ndarray, tracks: list[dict], K: np.ndarray,
               assembly: dict, info: dict) -> np.ndarray:
        """Return the complete dual-pane scene; never opens a window or camera."""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
            raise ValueError("frame_bgr must be an HxWx3 uint8 image")
        height, width = frame_bgr.shape[:2]
        matrix = np.asarray(K, dtype=np.float64)
        tracks = [track for track in tracks if int(track.get("class_id", -1)) in CLASS_COLORS]
        virtual = self.render_virtual(tracks, matrix, width, height, draw_axes=True)
        camera = frame_bgr.copy()
        region = info.get("roi_xyxy")
        if region is not None:
            region = np.asarray(region, dtype=float)
            if region.shape == (4,) and np.isfinite(region).all():
                x1, y1, x2, y2 = np.clip(np.rint(region).astype(int), [0, 0, 0, 0], [width, height, width, height])
                dimmed = (camera * .45).astype(np.uint8)
                dimmed[y1:y2, x1:x2] = camera[y1:y2, x1:x2]
                camera = dimmed
                cv2.rectangle(camera, (x1, y1), (x2 - 1, y2 - 1), (145, 115, 75), 1)
        for track in tracks:
            class_id = int(track["class_id"])
            color = (130, 130, 130) if _held(track) else CLASS_COLORS[class_id]
            mask = track.get("mask")
            if mask is not None and not track.get("detection_held"):
                mask = np.asarray(mask, dtype=bool)
                if mask.shape == (height, width):
                    camera[mask] = (.75 * camera[mask] + .25 * np.asarray(color)).astype(np.uint8)
                    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(camera, contours, -1, color, 2, cv2.LINE_AA)
            box = track.get("box")
            if box is not None:
                box = np.asarray(box)
                if box.shape == (4,) and np.isfinite(box).all():
                    x1, y1, x2, y2 = np.rint(np.clip(box, [0, 0, 0, 0], [width - 1, height - 1, width - 1, height - 1])).astype(int)
                    cv2.rectangle(camera, (x1, y1), (x2, y2), color, 1)
                    label = f"{class_id + 1:02d}  ID {track.get('track_id', '?')}"
                    if _held(track):
                        label += "  HELD"
                    cv2.putText(camera, label, (max(2, x1), max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                                .5, color, 2, cv2.LINE_AA)
            self._draw_axes(camera, track, matrix)
        canvas = np.full((CANVAS_SIZE[1], CANVAS_SIZE[0], 3), (33, 22, 14), dtype=np.uint8)
        for x in (24, 812):
            cv2.rectangle(canvas, (x, 104), (x + 764, 654), (49, 34, 23), -1)
            cv2.rectangle(canvas, (x, 104), (x + 764, 654), (69, 49, 34), 1)
            cv2.rectangle(canvas, (x, 670), (x + 764, 786), (49, 34, 23), -1)
        for name, image, x in (("camera", camera, 36), ("virtual", virtual, 824)):
            fitted, rect = _letterbox(image, 740, 498)
            canvas[146:644, x:x + 740] = fitted
            self.last_letterboxes[name] = (x + rect[0], 146 + rect[1], rect[2], rect[3])
        pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        white, muted, caution = (237, 244, 250), (159, 178, 195), (255, 197, 106)

        def text(x, y, value, size=18, color=white, max_width=None):
            value = str(value)
            if max_width:
                value = _fit_text(value, size, int(max_width))
            sprite, dx, dy = _text_sprite(value, size, tuple(color))
            pil.paste(sprite, (x + dx, y + dy), sprite)

        simulation = info.get("mode") == "simulation_truth"
        text(24, 18, "05 + 06  /  装配追踪", 29)
        text(24, 62, "青色 05 · 橙色 06     相机坐标 X 向右 / Y 向下 / Z 向前", 17, muted)
        draw.rounded_rectangle((812, 18, 1576, 58), radius=8,
                               fill=(61, 43, 23) if simulation else (18, 50, 58))
        source_label = {"image": "图片推理", "video": "视频推理", "phone": "手机相机"}.get(info.get("source_kind"), "实时相机")
        if info.get("synthetic_input") and info.get("source_kind") in {"image", "video"}:
            source_label = "合成" + source_label
        text(828, 24, "仿真预演 · 使用已知位姿，不是识别结果" if simulation else source_label + " · 分割与三维位姿估计", 21,
             caution if simulation else (91, 221, 229))
        status = "仿真真值驱动" if simulation else ("内参已加载" if info.get("calibrated") else "未标定 · 位置仅供估算")
        stage = str(info.get("stage_zh", ""))
        threshold = "" if simulation else f"   阈值 {float(info.get('confidence', .4)):.2f}"
        text(824, 65, f"{status}   {float(info.get('fps', 0)):.1f} FPS{threshold}   {stage}", 17, muted, 740)
        text(40, 112, "01  " + source_label + " · 轮廓 / 编号 / 位姿" if not simulation else "01  仿真输入 · 非真实摄像头", 19)
        text(828, 112, "02  实际 CAD 网格 · 相同内参与视角", 19)
        if self.last_render_stats["objects_drawn"] == 0:
            text(1016, 352, "等待有效的 05 / 06 位姿", 24, muted)
            text(1002, 396, "目标移出后，虚拟场景同步清空", 18, muted)
        elif self.last_render_stats["held_objects"]:
            text(842, 608, "灰色模型：暂存旧位姿，并非当前帧估计", 17, caution)
        for class_id, x in ((4, 40), (5, 828)):
            candidates = [track for track in tracks if int(track["class_id"]) == class_id]
            candidates.sort(key=lambda track: (_held(track), -float(track.get("confidence", 0))))
            item = candidates[0] if candidates else None
            color = tuple(reversed(CLASS_COLORS[class_id]))
            label = f"积木 {class_id + 1:02d}"
            if item is not None:
                label += f"   ID {item.get('track_id', '?')}"
            text(x, 677, label, 21, color)
            pose = _pose(item) if item else None
            if pose is None:
                state_text = "等待目标" if item is None else ("目标暂时丢失" if item.get("detection_held") else "已检测 · 有效位姿尚未解出")
                text(x, 715, state_text, 20, muted)
                text(x, 749, "完整放入工作区，停稳后观察" if not simulation else "此阶段没有可用模型位姿", 17, muted)
                continue
            if _held(item):
                pose_status = f"旧位姿暂存 {float(item.get('pose_age_s', 0)) * 1000:.0f} ms"
            else:
                pose_status = "已知位姿（仿真）" if simulation else "当前位姿估计"
            text(x + 270, 680, pose_status, 17, caution if _held(item) else muted, 455)
            xyz = pose[:3, 3] * 1000
            angles = cv2.RQDecomp3x3(pose[:3, :3])[0]
            text(x, 713, f"X {xyz[0]:+.2f}    Y {xyz[1]:+.2f}    Z {xyz[2]:.2f}  mm", 21)
            text(x, 750, f"姿态 XYZ  {angles[0]:+.1f}° / {angles[1]:+.1f}° / {angles[2]:+.1f}°", 17, muted)
        draw.rounded_rectangle((24, 801, 1576, 842), radius=6, fill=(22, 42, 51))
        state = assembly.get("state", "unknown")
        state_label = STATE_LABELS.get(state, STATE_LABELS["unknown"])
        if state == "unknown" and any(word in str(assembly.get("reason", ""))
                                      for word in ("held", "pending", "stale", "invalid_or_missing_pose")):
            state_label = "遮挡或位姿不稳定，暂无法确认"
        if simulation:
            state_label = "仿真几何检查 · " + state_label
        text(40, 808, state_label, 21, caution if state != "estimated_connected" else (109, 229, 186), 715)
        metrics = assembly.get("metrics") or {}
        metrics = dict(metrics)
        for meter_key, millimeter_key in (("radial_error_m", "lateral_error_mm"), ("insertion_depth_m", "insertion_depth_mm"),
                                          ("axial_gap_m", "axial_gap_mm")):
            if isinstance(metrics.get(meter_key), (float, int)):
                metrics.setdefault(millimeter_key, metrics[meter_key] * 1000)
        metric_parts = []
        for key, label, suffix in (("lateral_error_mm", "横向", "mm"), ("axis_angle_deg", "轴角", "°"),
                                   ("insertion_depth_mm", "插入", "mm"), ("axial_gap_mm", "间隙", "mm")):
            value = metrics.get(key)
            if isinstance(value, (float, int)) and np.isfinite(value):
                metric_parts.append(f"{label} {value:.2f}{suffix}")
        progress = assembly.get("confirmation_progress")
        if isinstance(progress, (float, int)) and np.isfinite(progress) and state == "candidate":
            metric_parts.append(f"确认 {progress:.0%}" if 0 <= progress <= 1 else f"确认 {progress:g}")
        text(824, 813, "  /  ".join(metric_parts) or "连接状态依据几何关系估计", 17, muted, 730)
        text(24, 847, "XYZ 按现有 CAD 尺度估计；实际尺寸未核验。连接判断为几何估计，需现场确认。", 15, muted)
        default_keys = "C 摄像头 / V 仿真预演 / R 工作区 / F 全画面 / +/- 阈值 / S 截图 / Q 退出"
        text(24, 872, info.get("instructions", default_keys), 16, white, 1550)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
