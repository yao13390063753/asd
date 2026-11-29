"""Reproduce bounded STL connector inspection; writes only beside this script."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pair05_geometry import load_pair_config, nominal_mating_transform


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect():
    paths = [ROOT / "data" / "bricks_corrected" / f"brick_complete_{part:02d}.stl" for part in (5, 6)]
    meshes = [trimesh.load_mesh(path, process=True) for path in paths]
    config = load_pair_config()
    components = meshes[0].split(only_watertight=False)
    pin = max((component for component in components if len(component.faces) > 100),
              key=lambda component: np.linalg.eigvalsh(np.cov(component.vertices.T))[-1]
              / np.linalg.eigvalsh(np.cov(component.vertices.T))[-2])
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(pin.vertices.T))
    axis = eigenvectors[:, -1]
    if axis[2] < 0:
        axis = -axis
    center = pin.centroid
    offset = pin.vertices - center
    axial = offset @ axis
    radial = np.linalg.norm(offset - axial[:, None] * axis, axis=1)
    base = max(components, key=lambda component: component.area)
    sections = []
    for axis_index in range(3):
        for sign in (-1, 1):
            for position in (0.9999, 0.95, 0.85, 0.5):
                normal = np.eye(3)[axis_index]
                segments = trimesh.intersections.mesh_plane(meshes[1], normal, normal * position * sign)
                radius = np.linalg.norm(np.delete(segments.reshape(-1, 3), axis_index, axis=1), axis=1)
                inner = radius[radius < 0.7]
                sections.append({"axis": "xyz"[axis_index], "sign": sign, "position_raw": position,
                                 "inner_radius_min_raw": float(inner.min()),
                                 "inner_radius_max_raw": float(inner.max())})
    report = {
        "source": "bounded_inspection_of_supplied_stl_files",
        "physical_measurement": False, "physical_connection_validation": False,
        "mesh_unit_to_meter_inherited": config["mesh_unit_to_meter"],
        "physical_scale_verified": False,
        "models": [{"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                    "bounds_raw": mesh.bounds.tolist(), "extents_raw": mesh.extents.tolist(),
                    "vertices_after_in_memory_merge": len(mesh.vertices), "faces": len(mesh.faces),
                    "watertight_after_in_memory_merge": bool(mesh.is_watertight)}
                   for path, mesh in zip(paths, meshes)],
        "pin05": {"axis_model": axis.tolist(), "center_raw": center.tolist(),
                  "tip_raw": (center + axial.max() * axis).tolist(),
                  "radius_max_raw": float(radial.max()), "full_shaft_length_raw": float(np.ptp(axial)),
                  "base_axial_max_from_pin_center_raw": float(((base.vertices - center) @ axis).max()),
                  "exposed_pin_length_lower_bound_raw": float(axial.max() - ((base.vertices - center) @ axis).max())},
        "socket06_sections": sections,
        "nominal_transform_model06_to_model05_m": nominal_mating_transform(config).tolist(),
        "mating_candidate_depth_m": config["mating_candidate"]["insertion_depth_m"],
        "findings": [
            "05 contains an oblique cylindrical pin on a wedge/base; no nonidentity whole-mesh symmetry is assumed.",
            "06 has three axis-aligned through-bores with six entrances, inner nominal radius about 0.30 raw units.",
            "05 pin maximum radius is approximately 0.30 raw units: nominal zero clearance, not a proven mechanical fit.",
            "The +X entrance is not flared like the other five; 24 cube rotations are not exact mesh symmetries.",
            "The estimator enumerates actual connector frames and ignores circular-interface roll, not whole-object asymmetry.",
            "At nominal depth 1.8 raw units, the near cube face is axially above all base vertices; this excludes base contact in that candidate orientation.",
            "No exact triangle collision/solid contact validation was performed; 05 mesh is not watertight and bore tessellation can interfere with pin.",
            "Depth interval 1.5 to 2.15 raw units is a demo assumption, not an annotated physical seating or latch condition.",
        ],
    }
    (OUTPUT / "geometry_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    transform = nominal_mating_transform(config).copy()
    transform[:3, 3] /= config["mesh_unit_to_meter"]
    socket = meshes[1].copy()
    socket.apply_transform(transform)
    all_vertices = np.vstack((meshes[0].vertices, socket.vertices))
    center_bounds = (all_vertices.min(axis=0) + all_vertices.max(axis=0)) / 2
    radius_bounds = np.ptp(all_vertices, axis=0).max() / 2 * 1.10
    fig = plt.figure(figsize=(15, 5))
    for index, (elevation, azimuth) in enumerate(((20, 35), (20, 120), (65, 35))):
        ax = fig.add_subplot(1, 3, index + 1, projection="3d")
        for mesh, color, alpha in ((meshes[0], "#f5a64c", 1), (socket, "#439ee8", 0.4)):
            ax.add_collection3d(Poly3DCollection(mesh.triangles, facecolors=color,
                                               edgecolor="none", alpha=alpha))
        for setter, value in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center_bounds):
            setter(value - radius_bounds, value + radius_bounds)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elevation, azimuth)
        ax.set_xlabel("X / raw CAD unit"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_title("05 pin into 06 +Z entrance")
    fig.suptitle("Inferred candidate only | depth 1.8 CAD units | translucent socket | no physical validation")
    fig.tight_layout(); fig.savefig(OUTPUT / "candidate_mating.png", dpi=140); plt.close(fig)
    print(json.dumps({"report": str(OUTPUT / "geometry_audit.json"), "pin_axis": axis.tolist(),
                      "pin_radius_raw": float(radial.max()), "nominal_clearance_raw": 0.3 - float(radial.max())}))


if __name__ == "__main__":
    inspect()
