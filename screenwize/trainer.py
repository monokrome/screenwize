"""Training utilities for the classifier."""

import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image


class MultiLabelDataset(Dataset):
    """Dataset for multi-label classification from manifest CSV."""

    def __init__(self, data_dir: Path, transform=None):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "images"
        self.manifest_path = self.data_dir / "labels.csv"
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Load manifest and discover classes
        self.samples = []
        all_labels = set()

        with open(self.manifest_path) as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if len(row) >= 2:
                    filename = row[0]
                    labels = [l.strip() for l in row[1].split(",") if l.strip()]
                    if labels:
                        self.samples.append((filename, labels))
                        all_labels.update(labels)

        self.classes = sorted(all_labels)
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.num_classes = len(self.classes)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, labels = self.samples[idx]
        img_path = self.images_dir / filename
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Multi-hot encoding
        target = torch.zeros(self.num_classes)
        for label in labels:
            target[self.class_to_idx[label]] = 1.0

        return image, target


class LabeledFramesDataset(Dataset):
    """Dataset of labeled frame images organized in folders (single-label)."""

    def __init__(self, data_dir: Path, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Discover classes from subdirectories
        self.classes = sorted([d.name for d in self.data_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        # Collect all image paths
        self.samples = []
        for cls in self.classes:
            cls_dir = self.data_dir / cls
            for img_path in cls_dir.glob("*.png"):
                self.samples.append((img_path, self.class_to_idx[cls]))
            for img_path in cls_dir.glob("*.jpg"):
                self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def train_model(
    model: nn.Module,
    data_dir: Path,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 0.001,
    device: str = "cpu",
    save_path: Path | None = None,
    multi_label: bool = False,
) -> dict:
    """
    Train the classifier on labeled frames.

    Args:
        model: The model to train
        data_dir: Directory with class subdirectories (single-label) or manifest CSV (multi-label)
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        device: Device to train on
        save_path: Where to save the trained model
        multi_label: Use multi-label classification with BCE loss

    Returns:
        Training history dict
    """
    if multi_label:
        dataset = MultiLabelDataset(data_dir)
    else:
        dataset = LabeledFramesDataset(data_dir)

    if len(dataset) == 0:
        raise ValueError(f"No images found in {data_dir}")

    print(f"Found {len(dataset)} images across {len(dataset.classes)} classes:")
    if multi_label:
        label_counts = {cls: 0 for cls in dataset.classes}
        for _, labels in dataset.samples:
            for label in labels:
                label_counts[label] += 1
        for cls in dataset.classes:
            print(f"  {cls}: {label_counts[cls]}")
    else:
        for cls in dataset.classes:
            count = sum(1 for _, c in dataset.samples if c == dataset.class_to_idx[cls])
            print(f"  {cls}: {count}")

    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset.transform = train_transform

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    model.to(device)
    model.train()

    if multi_label:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history = {"loss": [], "accuracy": []}

    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if multi_label:
                # Multi-label accuracy: % of correct predictions per sample
                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct += (preds == labels).all(dim=1).sum().item()
                total += labels.size(0)
            else:
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        scheduler.step()

        epoch_loss = running_loss / len(loader)
        epoch_acc = 100.0 * correct / total
        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_acc)

        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")

    return history
