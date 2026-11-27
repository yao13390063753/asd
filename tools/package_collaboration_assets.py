"""Build a portable handoff archive with the final dataset and checkpoints."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "collaboration_data" / "asd_project_assets.zip"


def main() -> None:
    dataset = ROOT / "data/demo_v4/yolo_v4"
    required = [
        dataset / "data.yaml",
        ROOT / "final_results/best.pt",
        ROOT / "final_results/experiments/demo_v3_best.pt",
        ROOT / "downloads/pretrained/yolo11n-seg.pt",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing handoff assets: {missing}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[Path, str]] = []
    for path in sorted(dataset.rglob("*")):
        if path.is_file() and path.name != "data.yaml":
            entries.append((path, path.relative_to(ROOT).as_posix()))
    for path in sorted((ROOT / "data/bricks_corrected").glob("*.stl")):
        entries.append((path, path.relative_to(ROOT).as_posix()))
    for rel in ("final_results/best.pt", "final_results/experiments/demo_v3_best.pt",
                "downloads/pretrained/yolo11n-seg.pt"):
        path = ROOT / rel
        entries.append((path, path.relative_to(ROOT).as_posix()))

    config = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    config["path"] = "data/demo_v4/yolo_v4"
    config_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    manifest = {
        "purpose": "ASD brick recognition collaboration handoff",
        "dataset": "v4 synthetic YOLO segmentation dataset",
        "train_images": len(list((dataset / "images/train").glob("*.png"))),
        "val_images": len(list((dataset / "images/val").glob("*.png"))),
        "entries": [{"path": name, "bytes": path.stat().st_size} for path, name in entries],
        "note": "Extract at repository root; paths in data.yaml are portable relative to that root.",
    }

    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as archive:
        archive.writestr("data/demo_v4/yolo_v4/data.yaml", config_text)
        archive.writestr("collaboration_data/assets_manifest.json",
                         json.dumps(manifest, indent=2, ensure_ascii=False))
        for index, (path, name) in enumerate(entries, 1):
            archive.write(path, name)
            if index % 500 == 0 or index == len(entries):
                print(f"archived {index}/{len(entries)} assets")
    print(f"created={OUTPUT} bytes={OUTPUT.stat().st_size}")


if __name__ == "__main__":
    main()
