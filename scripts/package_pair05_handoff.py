"""Create deterministic local asset bundles for the public 05/06 source checkout.

No downloads, model loading, training, Git operations, or camera access. Default
output is collaboration_data/ (ignored by Git). Run only after model selection.
The original 1.29 GB data.zip and all camera captures are deliberately excluded.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
FIXED_DATE = (1980, 1, 1, 0, 0, 0)
DATA_EXTENSIONS = {".png", ".jpg", ".jpeg", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".npy", ".npz"}
DATA_DIRECTORIES = {"images", "labels", "masks", "occluders", "amodal", "meta", "validation_raw"}
DATA_METADATA = {"sources.json", "dataset.yaml", "data.yaml", "dataset_summary.json", "label_audit.json"}
FORBIDDEN_PARTS = {".git", ".venv", ".codex", ".aws", "__pycache__", "real_pair_demo", "camera_captures"}
PORTABLE_ROOTS = ("data/", "final_results/", "configs/", "scripts/")
FIXED_WEIGHTS = (
    "final_results/best.pt",
    "final_results/pair05_best.pt",
    "final_results/rotation_regressor_v4_occlusion_best.pt",
)
TRAINING_PLOTS = ("results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
                  "BoxF1_curve.png", "BoxP_curve.png", "BoxPR_curve.png", "BoxR_curve.png",
                  "MaskF1_curve.png", "MaskP_curve.png", "MaskPR_curve.png", "MaskR_curve.png")
PUBLIC_DIAGNOSTICS = ("selected_summary.json", "training_config.json", "training_results.csv",
                      "training_curves.png", "confusion_matrix.png", "visual_provenance.json", "SHA256.json",
                      "failure_montage.jpg", "success_montage.jpg",
                      *(f"failure_{index:02d}.jpg" for index in range(1, 7)))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def project_file(root: Path, relative: str | Path) -> Path:
    path = Path(relative)
    path = (root / path if not path.is_absolute() else path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Required project file missing or outside project: {relative}")
    parts = path.relative_to(root).parts
    if any(part.lower() in FORBIDDEN_PARTS or part.startswith(".") for part in parts):
        raise ValueError(f"Forbidden private/cache path: {relative}")
    if path.name.lower() in {"data.zip", "credentials", "credentials.json", "secrets.json"}:
        raise ValueError(f"Excluded private/archive file: {relative}")
    return path


def portable_path(value: str, root: Path) -> str:
    """Make metadata paths portable; retain original bytes' SHA in the manifest."""
    normalized = value.replace("\\", "/")
    root_text = root.as_posix()
    if normalized.lower().startswith(root_text.lower() + "/"):
        return normalized[len(root_text) + 1:]
    absolute = bool(re.match(r"^[A-Za-z]:/|^/", normalized))
    if not absolute:
        return value
    for marker in PORTABLE_ROOTS:
        index = normalized.lower().find("/" + marker)
        if index >= 0:
            return normalized[index + 1:]
    return "source_file:" + PurePosixPath(normalized).name


def sanitize_metadata(value, root: Path):
    if isinstance(value, dict):
        return {key: sanitize_metadata(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_metadata(item, root) for item in value]
    if isinstance(value, str):
        return portable_path(value, root)
    return value


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _unquote(value: str) -> str:
    value = value.strip()
    if value[:1] == value[-1:] and value[:1] in {"'", '"'}:
        return value[1:-1]
    return value


def portable_yaml(data: bytes, relative: str, root: Path) -> bytes:
    """Export simple generated dataset YAML without machine-specific path keys.

    For Ultralytics, call model.train(data=str(Path(yaml).resolve()), ...).
    Removing path makes the absolute YAML parent the dataset root. Split paths
    are rewritten relative to that parent, including training image-list files.
    """
    text = data.decode("utf-8-sig")
    parent = PurePosixPath(relative).parent.as_posix()
    path_line = re.search(r"^path:\s*(.*?)\s*$", text, flags=re.MULTILINE)
    source_base = portable_path(_unquote(path_line.group(1)), root) if path_line else parent
    if source_base in {"", "."}:
        source_base = "."
    output = []
    for line in text.splitlines():
        if re.match(r"^path:", line):
            continue
        match = re.match(r"^(train|val|test):\s*(.*?)\s*$", line)
        if match and match.group(2) not in {"", "null", "~"}:
            field, value = match.groups()
            if value.lstrip().startswith(("[", "{")):
                raise ValueError(f"Unsupported complex YAML split; export a scalar image list first: {relative}:{field}")
            value = _unquote(value)
            normalized = portable_path(value, root).replace("\\", "/")
            absolute = bool(re.match(r"^[A-Za-z]:[\\/]|^/", value))
            target = normalized if absolute else posixpath.normpath(posixpath.join(source_base, normalized))
            if target.startswith("source_file:") or target.startswith("../"):
                raise ValueError(f"Dataset split points outside available project data: {relative}:{field}")
            line = f"{field}: {json.dumps(posixpath.relpath(target, parent), ensure_ascii=False)}"
        else:
            match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*([\"']?[A-Za-z]:[\\/].*|[\"']?/[^/].*)$", line)
            if match:
                line = f"{match.group(1)}: {json.dumps(portable_path(_unquote(match.group(2)), root), ensure_ascii=False)}"
        output.append(line)
    return ("\n".join(output) + "\n").encode("utf-8")


def portable_image_list(data: bytes, relative: str, root: Path) -> bytes:
    parent = PurePosixPath(relative).parent.as_posix()
    lines = []
    for value in data.decode("utf-8-sig").splitlines():
        if not value.strip():
            continue
        normalized = portable_path(value.strip(), root).replace("\\", "/")
        if normalized.startswith("source_file:"):
            raise ValueError(f"Cannot locate image-list entry inside bundle: {relative}")
        if bool(re.match(r"^[A-Za-z]:[\\/]|^/", value.strip())):
            normalized = "./" + posixpath.relpath(normalized, parent)
        lines.append(normalized)
    return ("\n".join(lines) + "\n").encode("utf-8")


@dataclass(frozen=True)
class Entry:
    source: Path
    name: str
    role: str
    payload: bytes | None = None
    source_digest: str | None = None
    source_description: str | None = None


def entry_for(root: Path, path: str | Path, role: str, portable: bool = False) -> Entry:
    source = project_file(root, path)
    name = source.relative_to(root).as_posix()
    payload = None
    if portable:
        raw = source.read_bytes()
        if source.suffix.lower() == ".json":
            original = json.loads(raw.decode("utf-8-sig"))
            portable_value = sanitize_metadata(original, root)
            # Dataset manifests hash their original metadata bytes. Do not
            # reformat already-portable JSON merely to sort keys or whitespace.
            if portable_value != original:
                payload = json_bytes(portable_value)
        elif source.suffix.lower() in {".yaml", ".yml"}:
            payload = portable_yaml(raw, name, root)
        elif source.name.endswith("_images.txt"):
            payload = portable_image_list(raw, name, root)
    return Entry(source, name, role, payload,
                 sha256_bytes(raw) if payload is not None else None)


def runtime_entries(root: Path, selected: str, include_replay: bool = False) -> list[Entry]:
    selected_file = project_file(root, selected)
    selected_name = selected_file.relative_to(root).as_posix()
    if selected_file.suffix != ".pt" or not selected_name.startswith("final_results/"):
        raise ValueError("--selected-seg must name the chosen .pt file under final_results/")
    names = list(dict.fromkeys((*FIXED_WEIGHTS, selected_name)))
    entries = [entry_for(root, name, "selected_segmentation" if name == selected_name else
                         ("rotation_checkpoint" if "rotation_" in name else "baseline_segmentation")) for name in names]
    entries += [entry_for(root, f"data/bricks_corrected/brick_complete_{part:02d}.stl", "runtime_cad_mesh")
                for part in range(1, 21)]
    for name in ("configs/pose_catalog.yaml", "configs/pair_05_06.yaml", "configs/demo_classes.yaml"):
        entries.append(entry_for(root, name, "runtime_config"))
    for name in ("final_results/pair05_model_selection.json", "final_results/pair05_occlusion/connection_rule.json",
                 "final_results/pair05_occlusion/evaluation_selection.json",
                 "final_results/pair05_occlusion/evaluation_final_test.json"):
        if (root / name).is_file():
            entries.append(entry_for(root, name, "selection_or_rule_provenance", portable=True))
    replay = root / "final_results/pair05_occlusion/replay"
    manifest_path = replay / "replay_manifest.json"
    replay_files = ("synthetic_hand_occlusion.avi", "camera.yaml", "replay_manifest.json")
    replay_present = any((replay / filename).exists() for filename in replay_files)
    if include_replay or replay_present:
        if not manifest_path.is_file():
            raise ValueError("Replay is missing its completed synthetic-source manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if (manifest.get("source") != "synthetic_procedural_hand_replay"
                or manifest.get("completed") is not True
                or manifest.get("contains_real_camera_frames") is not False):
            raise ValueError("Replay must be completed and explicitly contain only synthetic procedural hand frames")
        video = project_file(root, replay / "synthetic_hand_occlusion.avi")
        if video.stat().st_size == 0 or sha256_file(video) != manifest.get("video_sha256"):
            raise ValueError("Replay video is empty or does not match its manifest SHA-256")
        for filename in ("synthetic_hand_occlusion.avi", "camera.yaml", "replay_manifest.json"):
            entries.append(entry_for(root, replay / filename, "verified_synthetic_replay", portable=True))
    byte_count = sum(len(item.payload) if item.payload is not None else item.source.stat().st_size for item in entries)
    if byte_count >= 100_000_000:
        raise ValueError(f"Runtime assets exceed the 100 MB handoff budget ({byte_count} bytes)")
    return entries


def old_validation_entries(root: Path, source_archive: Path) -> list[Entry]:
    """Carry only 80 original validation masks/meta, never the whole source ZIP."""
    sources_path = project_file(root, "data/pair05_finetune/sources.json")
    rows = [row for row in json.loads(sources_path.read_text(encoding="utf-8"))["sources"] if row["split"] == "val"]
    entries, missing = [], []
    for row in rows:
        for folder, suffix, key in (("masks", ".png", "mask_archive_entry"), ("meta", ".json", "metadata_archive_entry")):
            relative = f"data/pair05_finetune/validation_raw/{folder}/{row['stem']}{suffix}"
            if (root / relative).is_file():
                # Already included by the dataset folder walk.
                continue
            member = row[key]
            expected = f"data/demo_monocular_pose_v1/raw/{folder}/{row['stem']}{suffix}"
            if member != expected:
                raise ValueError(f"Unexpected original validation archive member: {member}")
            missing.append((relative, member, suffix))
    if missing:
        if not source_archive.is_file():
            raise ValueError("Original validation masks/meta are not extracted and --source-archive is unavailable")
        with zipfile.ZipFile(source_archive) as archive:
            for relative, member, suffix in missing:
                raw = archive.read(member)
                payload = raw
                if suffix == ".json":
                    original = json.loads(raw.decode("utf-8-sig"))
                    portable_value = sanitize_metadata(original, root)
                    if portable_value != original:
                        payload = json_bytes(portable_value)
                entries.append(Entry(source_archive, relative, "original_validation_raw_mask_or_metadata", payload,
                                     sha256_bytes(raw), "original_archive_member:" + member))
    return entries


def diagnostic_entries(root: Path) -> list[Entry]:
    """Only named plots/reports with explicit synthetic-source provenance."""
    entries = []
    source_manifest = root / "final_results/pair05_occlusion/training_sources.json"
    training = root / "final_results/pair05_occlusion/training_run"
    plot_files = [training / name for name in TRAINING_PLOTS if (training / name).is_file()]
    if plot_files:
        provenance = json.loads(project_file(root, source_manifest).read_text(encoding="utf-8-sig"))
        origins = {item.get("origin") for item in provenance.get("sources", [])}
        if not origins or not origins <= {"occlusion_train", "old_train_only"}:
            raise ValueError("Training plots require known synthetic-only mixture provenance")
        entries.extend(entry_for(root, path, "synthetic_training_curve_or_confusion") for path in plot_files)
    public = root / "reports/pair05_occlusion"
    present = [public / name for name in PUBLIC_DIAGNOSTICS if (public / name).is_file()]
    if present:
        provenance = json.loads(project_file(root, public / "visual_provenance.json").read_text(encoding="utf-8-sig"))
        summary = json.loads(project_file(root, public / "selected_summary.json").read_text(encoding="utf-8-sig"))
        if (provenance.get("synthetic_only") is not True or summary.get("synthetic_only") is not True
                or provenance.get("source_dataset") != "data/pair05_occlusion_v1"
                or provenance.get("source_split") != "test"
                or provenance.get("selection_frozen_before_test") is not True
                or provenance.get("model_sha256") != summary.get("selected_checkpoint_sha256")):
            raise ValueError("Public diagnostics must describe the frozen synthetic-only test evaluation")
        hashes = json.loads(project_file(root, public / "SHA256.json").read_text(encoding="utf-8-sig"))
        for path in present:
            if path.name != "SHA256.json" and sha256_file(path) != hashes.get(path.name):
                raise ValueError(f"Public diagnostic missing or mismatched SHA-256: {path.name}")
            entries.append(entry_for(root, path, "synthetic_test_diagnostic", portable=True))
    return entries


def dataset_entries(root: Path, new_dataset: str, source_archive: Path) -> list[Entry]:
    entries = []
    directories = ("data/pair05_finetune", new_dataset)
    for relative in directories:
        directory = (root / relative).resolve()
        if not directory.is_relative_to(root / "data") or not directory.is_dir():
            raise ValueError(f"Required synthetic dataset missing: {relative}")
        if directory.name == "real_pair_demo":
            raise ValueError("Camera captures are never included")
        if relative == new_dataset:
            summary_path = directory / "dataset_summary.json"
            if not summary_path.is_file() or json.loads(summary_path.read_text(encoding="utf-8")).get("complete") is not True:
                raise ValueError("New synthetic dataset is not marked complete; wait for generation to finish")
        for path in sorted(directory.rglob("*")):
            parts = path.relative_to(directory).parts
            allowed = (len(parts) == 1 and path.name in DATA_METADATA) or (len(parts) > 1 and parts[0] in DATA_DIRECTORIES)
            if allowed and path.is_file() and path.suffix.lower() in DATA_EXTENSIONS and not any(part.startswith(".") for part in parts):
                entries.append(entry_for(root, path, "new_synthetic_dataset" if relative == new_dataset else "original_pair_training_and_validation", portable=True))
    # Only explicit, small provenance/config files. Never include training run
    # previews, environment directories, or every checkpoint in an experiment.
    metadata = (
        "final_results/pair05_finetune/train/args.yaml",
        "final_results/pair05_finetune/train/results.csv",
        "final_results/pair05_finetune/requested_train_config.json",
        "final_results/pair05_occlusion/training_data.yaml",
        "final_results/pair05_occlusion/training_train_images.txt",
        "final_results/pair05_occlusion/training_sources.json",
        "final_results/pair05_occlusion/training_requested_config.json",
        "final_results/pair05_occlusion/training_completed.json",
        "final_results/pair05_occlusion/training_failure.json",
        "final_results/pair05_occlusion/training_run/args.yaml",
        "final_results/pair05_occlusion/training_run/results.csv",
        "final_results/pair05_occlusion/evaluation_selection.json",
        "final_results/pair05_occlusion/evaluation_final_test.json",
    )
    for name in metadata:
        if (root / name).is_file():
            entries.append(entry_for(root, name, "training_reproduction_metadata", portable=True))
    # The small six-image diagnostic set is synthetic source material, not a
    # camera capture; its provenance already records the original archive names.
    probe = root / "final_results/pair05_probe/inputs"
    if probe.is_dir():
        entries += [entry_for(root, path, "fixed_synthetic_probe_inputs", portable=True)
                    for path in sorted(probe.iterdir()) if path.is_file() and path.suffix.lower() in {".png", ".json"}]
    entries.extend(old_validation_entries(root, source_archive))
    entries.extend(diagnostic_entries(root))
    return entries


def readme(kind: str, selected: str, new_dataset: str) -> str:
    return f"""05 + 06 {kind} handoff

Extract this archive into the root of the GitHub source checkout (the directory
containing scripts/, configs/, README.md and run_pair05_demo.bat). Archive paths
are project-relative; do not add an extra asd/ directory.

Runtime mapping:
  final_results/best.pt: original 20-class segmentation baseline, preserved.
  final_results/pair05_best.pt: previous pair-specific segmentation baseline.
  final_results/rotation_regressor_v4_occlusion_best.pt: supplied rotation model.
  data/bricks_corrected/brick_complete_01.stl .. 20.stl: all 20 meshes required by
    the current runtime constructor, even when the demo uses only classes 05/06.
  Selected segmentation for this bundle: {selected}
  An extra occlusion checkpoint is included only when explicitly selected by
    --selected-seg. Other experimental weights are deliberately excluded.

Source code and dependencies are obtained from the GitHub checkout. Install its
requirements.txt into a local environment; environments are never bundled.
From the checkout root, run with the selected model explicitly:
  python scripts/pair05_demo.py --seg-weights {selected} --preview-uncalibrated --show
  python scripts/pair05_demo.py --mode simulation --show
If the verified synthetic replay is included, run actual inference on it:
  python scripts/pair05_demo.py --mode camera --source final_results/pair05_occlusion/replay/synthetic_hand_occlusion.avi --synthetic-input --loop-video --calibration final_results/pair05_occlusion/replay/camera.yaml --seg-weights {selected} --show
Replay files are included only when their manifest identifies them as
synthetic_procedural_hand_replay. No real camera capture is included.
All geometry and connection outputs remain estimates; physical CAD scale and
real-hand accuracy are not established by synthetic evaluation.

Optional dataset bundle:
  {new_dataset}/: newly rendered scenes, visible/amodal masks, occluders,
    metadata, YOLO labels and split provenance.
  data/pair05_finetune/: prior train/val/probe split needed for mixed training and
    comparable validation, including 267 original train images and 80 val images.
  data/pair05_finetune/validation_raw/: original 80 validation masks/meta,
    extracted from the source archive so diagnosis does not need all of data.zip.
  final_results/pair05_occlusion/training_data.yaml and training_train_images.txt:
    exact mixed-training recipe when present; image-list entries are relative
    to their list file, and dataset YAML split paths are relative to the YAML.
  final_results/pair05_finetune/train/args.yaml and results.csv: previous recipe.
  final_results/pair05_occlusion/training_run/: bounded named training curves,
    confusion plots, recorded hyperparameters and per-epoch results.
  reports/pair05_occlusion/: frozen synthetic-test summary, success/failure
    montages, up to six individual failures, and verified source/file hashes.

For portable Ultralytics training, pass an ABSOLUTE resolved YAML filename:
  python -c "import json; from pathlib import Path; from ultralytics import YOLO; c=json.loads(Path('final_results/pair05_finetune/requested_train_config.json').read_text()); c.pop('max_training_seconds',None); c.pop('source_checkpoint_sha256',None); c['data']=str(Path(c['data']).resolve()); c.update(project='final_results/reproduce_pair05',name='train'); YOLO('final_results/best.pt').train(**c)"
This is a retraining entry point, not a promise of bit-identical GPU weights.
It uses the recorded original hyperparameters without the machine-speed-dependent
wall-time stop callback; its maximum remains the recorded epoch count.
For the new experiment, substitute its training_data.yaml and
use the selected iteration's documented starting checkpoint/hyperparameters.
Do not rerun prepare_pair05_finetune.py on the already extracted dataset: its
preparation guard intentionally refuses to overwrite it. The 1.29 GB data.zip
is not required to train from the prepared datasets in this bundle.

Integrity and portability:
  PAIR05_HANDOFF_MANIFEST.json lists SHA-256 and byte size for every payload.
  Source SHA-256 is also recorded. Dataset YAML, image lists and JSON metadata
    may be rewritten inside this archive only to remove local absolute paths.
  *.sha256 beside each ZIP records the ZIP checksum. ZIP order, timestamps,
    permissions and metadata are fixed for deterministic same-input builds.
  No .git, .venv, credentials, camera captures, raw archive, logs, or unrelated
    checkpoints are included. This command does not upload anything.
"""


def build_bundle(destination: Path, entries: list[Entry], kind: str, selected: str,
                 new_dataset: str, overwrite: bool) -> dict:
    ordered = sorted(entries, key=lambda item: item.name)
    if len({item.name for item in ordered}) != len(ordered):
        raise ValueError("Duplicate archive path")
    rows = []
    for item in ordered:
        source_hash = item.source_digest or sha256_file(item.source)
        payload_hash = sha256_bytes(item.payload) if item.payload is not None else source_hash
        rows.append({"path": item.name, "role": item.role, "source_sha256": source_hash,
                     "source": item.source_description or item.name,
                     "sha256": payload_hash,
                     "bytes": len(item.payload) if item.payload is not None else item.source.stat().st_size,
                     "portable_metadata_rewrite": payload_hash != source_hash})
    manifest = {"schema_version": "1.0", "bundle_kind": kind, "selected_segmentation": selected,
                "files": rows, "payload_bytes": sum(row["bytes"] for row in rows),
                "metadata_integrity_note": "Already-portable JSON is byte-preserved. For rewritten provenance JSON, embedded historical checksums refer to original source files; source_sha256 and exported sha256 are listed separately.",
                "physical_scale_verified": False, "real_camera_accuracy_verified": False}
    selected_row = next((row for row in rows if row["path"] == selected), None)
    if selected_row is not None:
        manifest["selected_segmentation_sha256"] = selected_row["sha256"]
    selection_entry = next((item for item in ordered if item.name == "final_results/pair05_occlusion/evaluation_selection.json"), None)
    if selection_entry is not None:
        selection = json.loads((selection_entry.payload if selection_entry.payload is not None
                                else selection_entry.source.read_bytes()).decode("utf-8-sig"))
        manifest["frozen_selection_provenance"] = {
            "report": selection_entry.name,
            "source_checkpoint": selection["selected_weights"],
            "selected_sha256": selection["selected_sha256"],
            "packaged_alias": selected,
            "packaged_alias_matches_selected_sha256": (selected_row["sha256"] == selection["selected_sha256"])
            if selected_row is not None else None,
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Bundle exists; use --overwrite after reviewing it: {destination}")
    temporary = destination.with_suffix(destination.suffix + ".building")
    if temporary.exists():
        raise FileExistsError(f"Previous incomplete build exists: {temporary}")
    def put(archive, name, payload=None, source=None):
        info = zipfile.ZipInfo(name, date_time=FIXED_DATE)
        info.create_system = 3
        info.external_attr = 0o100644 << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        if source is None:
            archive.writestr(info, payload, compresslevel=6)
        else:
            with archive.open(info, "w", force_zip64=True) as target, source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    target.write(chunk)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            put(archive, "PAIR05_HANDOFF_MANIFEST.json", json_bytes(manifest))
            put(archive, "PAIR05_HANDOFF_README.txt", readme(kind, selected, new_dataset).encode("utf-8"))
            for item in ordered:
                put(archive, item.name, item.payload, item.source if item.payload is None else None)
        # Verify actual written bytes; this also detects a source modified during
        # packaging (e.g. a still-running training/generation job).
        with zipfile.ZipFile(temporary) as archive:
            for row in rows:
                digest = hashlib.sha256()
                with archive.open(row["path"]) as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != row["sha256"]:
                    raise RuntimeError(f"Source changed during build: {row['path']}")
        os.replace(temporary, destination)
    except BaseException:
        # Only remove this exact script-owned partial file, never recurse.
        if temporary.exists():
            temporary.unlink()
        raise
    checksum = sha256_file(destination)
    destination.with_suffix(destination.suffix + ".sha256").write_text(checksum + "  " + destination.name + "\n", encoding="ascii")
    destination.with_suffix(".manifest.json").write_bytes(json_bytes(manifest))
    return {"bundle": str(destination), "bytes": destination.stat().st_size, "sha256": checksum,
            "payload_files": len(rows), "payload_bytes": manifest["payload_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--runtime-only", action="store_true", help="default: only runtime assets")
    group.add_argument("--include-dataset", action="store_true", help="also create the synthetic reproducibility bundle")
    parser.add_argument("--selected-seg", default="final_results/pair05_best.pt",
                        help="explicitly selected local checkpoint; a new candidate is included only if named here")
    parser.add_argument("--new-dataset", default="data/pair05_occlusion_v1")
    parser.add_argument("--source-archive", type=Path, default=ROOT.parent / "data.zip",
                        help="only read old val masks/meta if not already extracted; archive itself is never bundled")
    parser.add_argument("--include-replay", action="store_true",
                        help="require verified synthetic replay; otherwise auto-include only when its manifest proves provenance")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "collaboration_data")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root = ROOT.resolve()
    output = args.output_dir.resolve()
    selected = project_file(root, args.selected_seg).relative_to(root).as_posix()
    runtime = runtime_entries(root, selected, args.include_replay)
    dataset = dataset_entries(root, args.new_dataset, args.source_archive) if args.include_dataset else None
    # Finish all required-input checks before writing any archive.
    plans = [(output / "pair05_runtime_assets.zip", runtime, "runtime_assets")]
    if dataset is not None:
        plans.append((output / "pair05_synthetic_reproduction.zip", dataset, "synthetic_reproduction"))
    for path, _, _ in plans:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Bundle exists; use --overwrite after reviewing it: {path}")
    results = [build_bundle(path, entries, kind, selected, args.new_dataset, args.overwrite)
               for path, entries, kind in plans]
    print(json.dumps({"uploaded": False, "bundles": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
