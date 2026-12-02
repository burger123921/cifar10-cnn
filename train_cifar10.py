"""CIFAR-10 CNN classifier with train/validation split, evaluation and plots.

Usage:
    python train_cifar10.py --epochs 10
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CIFAR10CNN(nn.Module):
    """A compact VGG-style CNN for 32x32 CIFAR-10 images."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # 32x32x3 -> 16x16x32
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
            # 16x16x32 -> 8x8x64
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),
            # 8x8x64 -> 4x4x128
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.30),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_loaders(data_root: Path, batch_size: int, val_size: int, seed: int):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    full_train = datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=eval_tf)

    generator = torch.Generator().manual_seed(seed)
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(full_train, [train_size, val_size], generator=generator)
    # Validation should be evaluated without augmentation.
    val_set.dataset = datasets.CIFAR10(root=str(data_root), train=True, download=False, transform=eval_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
            batch = labels.size(0)
            total_loss += loss.item() * batch
            correct += (logits.argmax(1) == labels).sum().item()
            total += batch
    return total_loss / total, correct / total


def evaluate_details(model, loader, criterion, device):
    model.eval()
    cm = np.zeros((10, 10), dtype=np.int64)
    total_loss, correct, total = 0.0, 0, 0
    misclassified = []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(1)
            batch = labels.size(0)
            total_loss += loss.item() * batch
            correct += (preds == labels).sum().item()
            total += batch
            for t, p in zip(labels.cpu().numpy(), preds.cpu().numpy()):
                cm[t, p] += 1
            wrong = (preds != labels).nonzero(as_tuple=True)[0].cpu().numpy()
            for idx in wrong:
                if len(misclassified) < 32:
                    misclassified.append((images[idx].cpu(), int(labels[idx]), int(preds[idx])))
                if len(misclassified) >= 32:
                    break
    per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "confusion_matrix": cm,
        "per_class_accuracy": per_class,
        "misclassified": misclassified,
    }


def unnormalize(tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_curves(history: dict, out_dir: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss curve")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train")
    axes[1].plot(epochs, history["val_acc"], marker="o", label="Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy curve")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def plot_misclassified(items, out_dir: Path) -> None:
    n = min(16, len(items))
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, (image, true_idx, pred_idx) in zip(axes.ravel(), items[:n]):
        ax.imshow(unnormalize(image))
        ax.set_title(f"T:{CLASSES[true_idx]}\nP:{CLASSES[pred_idx]}", fontsize=9)
        ax.axis("off")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Misclassified test samples")
    fig.tight_layout()
    fig.savefig(out_dir / "misclassified_examples.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience")
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = build_loaders(
        args.data_root, args.batch_size, args.val_size, args.seed
    )
    model = CIFAR10CNN().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best_val = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, False)
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train {train_loss:.4f}/{train_acc:.4f} "
            f"| val {val_loss:.4f}/{val_acc:.4f} | lr {history['lr'][-1]:.2e}",
            flush=True,
        )

        if val_acc > best_val + 1e-4:
            best_val, best_epoch, stale = val_acc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, args.out_dir / "best_model.pth")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate_details(model, test_loader, criterion, device)

    plot_curves(history, args.out_dir)
    plot_confusion_matrix(test["confusion_matrix"], args.out_dir)
    plot_misclassified(test["misclassified"], args.out_dir)

    metrics = {
        "seed": args.seed,
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val,
        "test_accuracy": test["accuracy"],
        "test_loss": test["loss"],
        "per_class_accuracy": {
            CLASSES[i]: float(test["per_class_accuracy"][i]) for i in range(10)
        },
        "confusion_matrix": test["confusion_matrix"].tolist(),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "elapsed_seconds": time.time() - started,
        "history": history,
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Test accuracy: {test['accuracy']:.4f} | best val: {best_val:.4f} @ epoch {best_epoch}", flush=True)
    print(f"Artifacts written to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
