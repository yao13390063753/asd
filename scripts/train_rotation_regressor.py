"""Train a class-conditioned, symmetry-aware rotation regressor on instance crops."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "downloads" / "torch"))

import numpy as np
import torch
import torch.nn.functional as functional
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


def root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def resolve_device(value: str) -> torch.device:
    """Accept PowerShell-friendly GPU indices as well as normal torch devices."""
    normalized = f"cuda:{value}" if value.isdigit() else value
    device = torch.device(normalized)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available; use --device cpu")
    return device


class RotationCropDataset(Dataset):
    def __init__(self, root: Path, split: str, training: bool = False) -> None:
        self.root = root
        self.records = [json.loads(line) for line in (root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        operations = []
        if training:
            operations.extend(
                [
                    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04),
                    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.20),
                ]
            )
        operations.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=ResNet18_Weights.DEFAULT.transforms().mean,
                                     std=ResNet18_Weights.DEFAULT.transforms().std),
            ]
        )
        self.transform = transforms.Compose(operations)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(self.root / record["image"]).convert("RGB")
        return (
            self.transform(image),
            torch.tensor(int(record["class_id"]), dtype=torch.long),
            torch.tensor(record["rotation_matrix_model_to_camera"], dtype=torch.float32),
        )


def rotation_6d_to_matrix(values: torch.Tensor) -> torch.Tensor:
    first = functional.normalize(values[..., 0:3], dim=-1)
    second_raw = values[..., 3:6]
    second = functional.normalize(second_raw - (first * second_raw).sum(dim=-1, keepdim=True) * first, dim=-1)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


class ClassConditionedRotationRegressor(nn.Module):
    """Shared visual rotation head conditioned by a compact class embedding."""
    def __init__(self, classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.class_embedding = nn.Embedding(classes, 32)
        self.head = nn.Sequential(
            nn.Linear(features + 32, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(256, 6),
        )

    def forward(self, images: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        visual = self.backbone(images)
        conditioned = torch.cat((visual, self.class_embedding(class_ids)), dim=1)
        return self.head(conditioned)


def load_symmetries(path: Path, classes: int, device: torch.device) -> list[torch.Tensor]:
    identity = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)
    result = [identity for _ in range(classes)]
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for model in config["models"]:
        matrices = [candidate["rotation_matrix"] for candidate in model.get("candidates", [])]
        if matrices:
            result[int(model["class_id"])] = torch.tensor(matrices, dtype=torch.float32, device=device)
    return result


def symmetry_chordal_loss(predicted: torch.Tensor, truth: torch.Tensor, classes: torch.Tensor,
                          symmetries: list[torch.Tensor]) -> torch.Tensor:
    losses = []
    for prediction, target, class_id in zip(predicted, truth, classes):
        equivalents = target.unsqueeze(0) @ symmetries[int(class_id)]
        losses.append(((prediction.unsqueeze(0) - equivalents) ** 2).sum(dim=(1, 2)).min())
    return torch.stack(losses).mean()


def rotation_angle_degrees(predicted: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    relative = predicted.transpose(-1, -2).unsqueeze(0) @ targets
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine))


def symmetry_angles(predicted: torch.Tensor, truth: torch.Tensor, classes: torch.Tensor,
                    symmetries: list[torch.Tensor]) -> tuple[list[float], list[float]]:
    raw, aware = [], []
    for prediction, target, class_id in zip(predicted, truth, classes):
        raw.append(float(rotation_angle_degrees(prediction, target.unsqueeze(0))[0]))
        equivalents = target.unsqueeze(0) @ symmetries[int(class_id)]
        aware.append(float(rotation_angle_degrees(prediction, equivalents).min()))
    return raw, aware


def percentile(values: list[float], value: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), value))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             symmetries: list[torch.Tensor], classes: int) -> dict:
    model.eval()
    losses, raw_angles, aware_angles = [], [], []
    with torch.no_grad():
        for images, class_ids, rotations in loader:
            images, class_ids, rotations = images.to(device), class_ids.to(device), rotations.to(device)
            predicted = rotation_6d_to_matrix(model(images, class_ids))
            losses.append(float(symmetry_chordal_loss(predicted, rotations, class_ids, symmetries)))
            raw, aware = symmetry_angles(predicted, rotations, class_ids, symmetries)
            raw_angles.extend(raw)
            aware_angles.extend(aware)
    return {
        "loss": float(np.mean(losses)),
        "raw_rotation_error_mean_deg": float(np.mean(raw_angles)),
        "raw_rotation_error_median_deg": percentile(raw_angles, 50),
        "symmetry_rotation_error_mean_deg": float(np.mean(aware_angles)),
        "symmetry_rotation_error_median_deg": percentile(aware_angles, 50),
        "symmetry_rotation_error_p90_deg": percentile(aware_angles, 90),
        "within_10deg": float(np.mean(np.asarray(aware_angles) <= 10.0)),
        "within_20deg": float(np.mean(np.asarray(aware_angles) <= 20.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/demo_rotation_v1")
    parser.add_argument("--symmetries", default="configs/symmetry_candidates.yaml")
    parser.add_argument("--output", default="final_results/rotation_regressor_best.pt")
    parser.add_argument("--run-dir", default="final_results/rotation_regressor_v1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--classes", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--init-checkpoint", default="")
    args = parser.parse_args()
    torch.manual_seed(20261128)
    np.random.seed(20261128)
    device = resolve_device(args.device)
    data = root_path(args.data)
    run_dir = root_path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_data = RotationCropDataset(data, "train", training=True)
    val_data = RotationCropDataset(data, "val", training=False)
    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                            pin_memory=device.type == "cuda")
    model = ClassConditionedRotationRegressor(args.classes, pretrained=not args.no_pretrained)
    model.to(device)
    if args.init_checkpoint:
        initial = torch.load(root_path(args.init_checkpoint), map_location=device, weights_only=False)
        model.load_state_dict(initial["model"])
    symmetries = load_symmetries(root_path(args.symmetries), args.classes, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best_median = math.inf
    output = root_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for images, class_ids, rotations in train_loader:
            images, class_ids, rotations = images.to(device), class_ids.to(device), rotations.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                predicted = rotation_6d_to_matrix(model(images, class_ids))
                loss = symmetry_chordal_loss(predicted, rotations, class_ids, symmetries)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach()))
        metrics = evaluate(model, val_loader, device, symmetries, args.classes)
        row = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), **metrics}
        history.append(row)
        print(json.dumps(row))
        if metrics["symmetry_rotation_error_median_deg"] < best_median:
            best_median = metrics["symmetry_rotation_error_median_deg"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": args.classes,
                    "architecture": "resnet18_shared_rotation_head_with_class_embedding_6d",
                    "crop_size": 224,
                    "symmetry_source": str(root_path(args.symmetries)),
                    "symmetry_status": "auto_candidates_need_human_review",
                    "epoch": epoch,
                    "metrics": metrics,
                },
                output,
            )
    fields = list(history[0])
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    summary = {"output": str(output), "best_symmetry_median_deg": best_median,
               "epochs": args.epochs, "train_instances": len(train_data), "val_instances": len(val_data),
               "init_checkpoint": str(root_path(args.init_checkpoint)) if args.init_checkpoint else None}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
