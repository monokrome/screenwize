"""Lightweight classifier model using MobileNetV3."""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from PIL import Image


class ScreenClassifier:
    """MobileNetV3-based screen state classifier."""

    def __init__(
        self,
        classes: list[str],
        weights_path: Optional[Path] = None,
        device: str = "cpu",
        multi_label: bool = False,
        threshold: float = 0.5,
    ):
        """
        Initialize classifier.

        Args:
            classes: List of class names (e.g., ["menu", "gameplay", "inventory"])
            weights_path: Path to saved weights (None = pretrained ImageNet)
            device: "cpu" or "cuda"
            multi_label: Use sigmoid for multi-label classification
            threshold: Confidence threshold for multi-label predictions
        """
        self.classes = classes
        self.device = device
        self.num_classes = len(classes)
        self.multi_label = multi_label
        self.threshold = threshold

        # Load MobileNetV3-small (very lightweight)
        self.model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)

        # Replace classifier head for our classes
        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, self.num_classes)

        if weights_path and weights_path.exists():
            self.model.load_state_dict(torch.load(weights_path, map_location=device))

        self.model.to(device)
        self.model.eval()

        # Standard ImageNet preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def predict(self, image: Image.Image) -> tuple[list[str], dict[str, float]]:
        """
        Predict class(es) for an image.

        Returns:
            (predicted_classes, all_confidences)
            - For single-label: predicted_classes has one element (top class)
            - For multi-label: predicted_classes has all classes above threshold
        """
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            if self.multi_label:
                probs = torch.sigmoid(outputs)[0]
            else:
                probs = torch.softmax(outputs, dim=1)[0]

        all_probs = {cls: probs[i].item() for i, cls in enumerate(self.classes)}

        if self.multi_label:
            # Return all classes above threshold
            predicted = [cls for cls, conf in all_probs.items() if conf >= self.threshold]
            # Sort by confidence descending
            predicted.sort(key=lambda c: all_probs[c], reverse=True)
        else:
            # Return single top class
            pred_idx = probs.argmax().item()
            predicted = [self.classes[pred_idx]]

        return predicted, all_probs

    def save(self, path: Path):
        """Save model weights."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def train_mode(self):
        """Set model to training mode."""
        self.model.train()

    def eval_mode(self):
        """Set model to evaluation mode."""
        self.model.eval()

    def export_onnx(self, path: Path, opset_version: int = 17) -> Path:
        """
        Export model to ONNX format.

        Args:
            path: Output path for .onnx file
            opset_version: ONNX opset version (17 recommended for MobileNetV3)

        Returns:
            Path to exported model
        """
        self.model.eval()
        path.parent.mkdir(parents=True, exist_ok=True)

        dummy_input = torch.randn(1, 3, 224, 224, device=self.device)

        torch.onnx.export(
            self.model,
            dummy_input,
            path,
            opset_version=opset_version,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={
                "image": {0: "batch"},
                "logits": {0: "batch"},
            },
        )

        return path
