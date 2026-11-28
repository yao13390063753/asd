"""Predict a known brick's rotation matrix from an isolated RGB crop."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet18_Weights

from monocular_geometry import ROOT, load_pose_catalog
from train_rotation_regressor import ClassConditionedRotationRegressor, resolve_device, rotation_6d_to_matrix


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="final_results/rotation_regressor_best.pt")
    parser.add_argument("--image", required=True)
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = resolve_device(args.device)
    checkpoint = torch.load(root_path(args.checkpoint), map_location=device, weights_only=False)
    classes = int(checkpoint["classes"])
    if not 0 <= args.class_id < classes:
        raise SystemExit(f"--class-id must be in [0, {classes - 1}]")
    model = ClassConditionedRotationRegressor(classes=classes, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    transform = transforms.Compose(
        [
            transforms.Resize((int(checkpoint.get("crop_size", 224)),) * 2),
            transforms.ToTensor(),
            transforms.Normalize(mean=ResNet18_Weights.DEFAULT.transforms().mean,
                                 std=ResNet18_Weights.DEFAULT.transforms().std),
        ]
    )
    image = transform(Image.open(root_path(args.image)).convert("RGB")).unsqueeze(0).to(device)
    class_ids = torch.tensor([args.class_id], dtype=torch.long, device=device)
    with torch.no_grad():
        rotation = rotation_6d_to_matrix(model(image, class_ids))[0].cpu().numpy()
    catalog = load_pose_catalog()
    result = {
        "class_id": args.class_id,
        "class_name": catalog[args.class_id]["name"],
        "coordinate_convention": "model_to_camera_opencv_rotation",
        "rotation_matrix": rotation.tolist(),
        "symmetry_status": checkpoint.get("symmetry_status"),
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        output = root_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
