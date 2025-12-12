"""Screen capture utilities."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import mss
from PIL import Image


@dataclass
class Frame:
    """A captured frame with metadata."""

    image: Image.Image
    timestamp: datetime
    label: Optional[str] = None
    confidence: Optional[float] = None

    def save(self, path: Path, include_label: bool = True) -> Path:
        """Save frame to disk. Returns the saved path."""
        filename = f"{self.timestamp.strftime('%Y%m%d_%H%M%S_%f')}"
        if include_label and self.label:
            filename = f"{self.label}/{filename}"

        filepath = path / f"{filename}.png"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(filepath)
        return filepath


class ScreenCapture:
    """Fast screen capture using mss."""

    def __init__(self, monitor: int = 1, resize: Optional[tuple[int, int]] = (224, 224)):
        """
        Initialize screen capture.

        Args:
            monitor: Monitor index (1 = primary)
            resize: Resize captured frames to this size (for model input)
        """
        self.monitor = monitor
        self.resize = resize
        self._sct = mss.mss()

    def grab(self) -> Frame:
        """Capture a single frame."""
        screenshot = self._sct.grab(self._sct.monitors[self.monitor])
        image = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

        if self.resize:
            image = image.resize(self.resize, Image.Resampling.LANCZOS)

        return Frame(image=image, timestamp=datetime.now())

    def close(self):
        """Clean up resources."""
        self._sct.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
