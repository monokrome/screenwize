"""Training daemon with WebSocket server for IPC with Rust overlay."""

import asyncio
import base64
import json
import io
import time
from pathlib import Path
from dataclasses import dataclass, field

from PIL import Image

# WebSocket server
try:
    import websockets
except ImportError:
    websockets = None


@dataclass
class DaemonState:
    """Daemon state tracking."""
    model_path: Path
    data_dir: Path
    frames_since_retrain: int = 0
    retrain_threshold: int = 50  # Retrain after this many new frames
    total_frames: int = 0
    trust_score: float = 0.0
    is_training: bool = False
    last_retrain: float = 0
    classes: set = field(default_factory=set)
    multi_label: bool = True
    recent_frames: list = field(default_factory=list)  # Track for undo (filename, labels)
    category: str = "a game"
    suggest_prompt: str | None = None


class TrainingDaemon:
    """WebSocket server that receives labeled frames and manages retraining."""

    def __init__(
        self,
        model_path: Path,
        data_dir: Path,
        host: str = "127.0.0.1",
        port: int = 9998,
        retrain_threshold: int = 50,
        device: str = "cpu",
        category: str = "a game",
        suggest_prompt: str | None = None,
    ):
        self.host = host
        self.port = port
        self.device = device
        self.suggester = None  # Lazy-loaded VLM
        self.state = DaemonState(
            model_path=model_path,
            data_dir=data_dir,
            retrain_threshold=retrain_threshold,
            category=category,
            suggest_prompt=suggest_prompt,
        )
        self.clients = set()
        self._setup_dirs()
        self._load_existing_data()

    def _setup_dirs(self):
        """Create necessary directories."""
        self.state.data_dir.mkdir(parents=True, exist_ok=True)
        (self.state.data_dir / "images").mkdir(exist_ok=True)

    def _load_existing_data(self):
        """Load existing class names and frame count."""
        manifest = self.state.data_dir / "labels.csv"
        if manifest.exists():
            import csv
            with open(manifest) as f:
                reader = csv.reader(f)
                next(reader, None)  # skip header
                for row in reader:
                    if len(row) >= 2:
                        self.state.total_frames += 1
                        labels = [l.strip() for l in row[1].split(",") if l.strip()]
                        self.state.classes.update(labels)

        # Also load from model's classes file if exists
        classes_file = self.state.model_path.with_suffix(".classes")
        if classes_file.exists():
            content = classes_file.read_text().strip()
            for line in content.split("\n"):
                if not line.startswith("#") and line.strip():
                    self.state.classes.add(line.strip())

        print(f"Loaded {self.state.total_frames} existing frames")
        print(f"Known classes: {sorted(self.state.classes)}")

    async def handle_client(self, websocket):
        """Handle a connected client."""
        self.clients.add(websocket)
        print(f"Client connected. Total clients: {len(self.clients)}")

        try:
            # Send initial state
            await self._send_state(websocket)

            async for message in websocket:
                await self._handle_message(websocket, message)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.clients.discard(websocket)
            print(f"Client disconnected. Total clients: {len(self.clients)}")

    async def _handle_message(self, websocket, message):
        """Handle incoming message from client."""
        try:
            data = json.loads(message)
            msg_type = data.get("type")

            if msg_type == "labeled_frame":
                await self._handle_labeled_frame(data)
            elif msg_type == "check_in_response":
                await self._handle_check_in_response(data)
            elif msg_type == "force_retrain":
                await self._trigger_retrain()
            elif msg_type == "get_state":
                await self._send_state(websocket)
            elif msg_type == "ping":
                await websocket.send(json.dumps({"type": "pong"}))
            elif msg_type == "undo_last":
                await self._handle_undo()
            elif msg_type == "suggest":
                await self._handle_suggest(data)

        except json.JSONDecodeError:
            print(f"Invalid JSON: {message[:100]}")
        except Exception as e:
            import traceback
            print(f"Error handling message: {e}")
            traceback.print_exc()

    async def _handle_labeled_frame(self, data):
        """Save a labeled frame and potentially trigger retraining."""
        image_b64 = data.get("image")
        labels = data.get("labels", [])

        if not image_b64 or not labels:
            return

        # Decode image
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes))

        # Save image
        filename = f"frame_{self.state.total_frames:06d}.png"
        image_path = self.state.data_dir / "images" / filename
        image.save(image_path)

        # Update manifest
        manifest = self.state.data_dir / "labels.csv"
        write_header = not manifest.exists()

        import csv
        with open(manifest, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["filename", "labels"])
            writer.writerow([filename, ",".join(labels)])

        # Update state
        self.state.total_frames += 1
        self.state.frames_since_retrain += 1
        # Strip +/- prefixes for class tracking (prefixes stay in CSV for training)
        clean_labels = [l.lstrip("+-") for l in labels]
        self.state.classes.update(clean_labels)
        self.state.recent_frames.append((filename, labels))

        # Keep only last 50 for undo
        if len(self.state.recent_frames) > 50:
            self.state.recent_frames.pop(0)

        print(f"Saved frame {self.state.total_frames}: {labels}")

        # Broadcast update to all clients
        await self._broadcast({
            "type": "frame_saved",
            "total_frames": self.state.total_frames,
            "frames_since_retrain": self.state.frames_since_retrain,
        })

        # Check if we should retrain
        if self.state.frames_since_retrain >= self.state.retrain_threshold:
            await self._trigger_retrain()

    async def _handle_check_in_response(self, data):
        """Handle response to a check-in prompt."""
        correct = data.get("correct", False)
        labels = data.get("labels")  # Corrected labels if not correct
        image_b64 = data.get("image")

        # Update trust
        if correct:
            self.state.trust_score = min(1.0, self.state.trust_score + 0.02)
        else:
            self.state.trust_score = max(0.0, self.state.trust_score - 0.1)

        # If corrected, save the frame with correct labels
        if not correct and labels and image_b64:
            await self._handle_labeled_frame({
                "image": image_b64,
                "labels": labels,
            })

        await self._broadcast({
            "type": "trust_updated",
            "trust_score": self.state.trust_score,
        })

    async def _handle_undo(self):
        """Undo the last submitted frame."""
        if not self.state.recent_frames:
            print("Nothing to undo")
            await self._broadcast({"type": "undo_failed", "reason": "Nothing to undo"})
            return

        filename, labels = self.state.recent_frames.pop()
        image_path = self.state.data_dir / "images" / filename

        # Remove image file
        if image_path.exists():
            image_path.unlink()
            print(f"Removed: {image_path}")

        # Rewrite manifest without this entry
        manifest = self.state.data_dir / "labels.csv"
        if manifest.exists():
            import csv
            rows = []
            with open(manifest) as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    rows.append(header)
                for row in reader:
                    if row and row[0] != filename:
                        rows.append(row)

            with open(manifest, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(rows)

        # Update counters
        self.state.total_frames = max(0, self.state.total_frames - 1)
        self.state.frames_since_retrain = max(0, self.state.frames_since_retrain - 1)

        print(f"Undid frame: {filename} [{', '.join(labels)}]")

        await self._broadcast({
            "type": "frame_undone",
            "filename": filename,
            "total_frames": self.state.total_frames,
            "frames_since_retrain": self.state.frames_since_retrain,
        })

    async def _handle_suggest(self, data):
        """Process a VLM suggestion request in the background."""
        image_path = data.get("image_path")
        if not image_path:
            return

        image_path = Path(image_path)
        if not image_path.exists():
            print(f"Suggest: image not found: {image_path}")
            return

        print(f"Suggest: processing {image_path.name}...")

        # Run VLM in executor to avoid blocking
        loop = asyncio.get_event_loop()
        try:
            suggestion = await loop.run_in_executor(None, self._do_suggest, image_path)
            print(f"Suggest: {image_path.name} -> {suggestion[:100]}...")

            await self._broadcast({
                "type": "suggestion",
                "image_path": str(image_path),
                "suggestion": suggestion,
            })
        except Exception as e:
            print(f"Suggest failed: {e}")
            await self._broadcast({
                "type": "suggestion_failed",
                "image_path": str(image_path),
                "error": str(e),
            })

    def _do_suggest(self, image_path: Path) -> str:
        """Run VLM suggestion (blocking, runs in thread pool)."""
        # Lazy load the suggester
        if self.suggester is None:
            from .suggest import LabelSuggester
            self.suggester = LabelSuggester(
                category=self.state.category,
                device=self.device,
            )

        # Format prompt template with placeholders
        prompt = self.state.suggest_prompt
        if prompt:
            current_labels = ", ".join(sorted(self.state.classes)) if self.state.classes else "none yet"
            prompt = prompt.format(
                category=self.state.category,
                current_labels=current_labels,
            )

        img = Image.open(image_path).convert("RGB")
        return self.suggester.suggest(img, prompt)

    async def _trigger_retrain(self):
        """Trigger model retraining."""
        if self.state.is_training:
            print("Already training, skipping...")
            return

        if self.state.total_frames < 10:
            print("Not enough frames to train")
            return

        self.state.is_training = True
        await self._broadcast({"type": "training_started"})

        try:
            # Run training in executor to not block
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._do_retrain)

            self.state.frames_since_retrain = 0
            self.state.last_retrain = time.time()

            await self._broadcast({
                "type": "training_complete",
                "model_path": str(self.state.model_path),
            })
            print("Training complete, model updated!")

        except Exception as e:
            print(f"Training failed: {e}")
            await self._broadcast({
                "type": "training_failed",
                "error": str(e),
            })
        finally:
            self.state.is_training = False

    def _do_retrain(self):
        """Actually perform the retraining (runs in thread pool)."""
        from .trainer import train_model
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        import torch.nn as nn

        print(f"Retraining on {self.state.total_frames} frames...")

        classes = sorted(self.state.classes)

        # Create fresh model
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(classes))

        # Train
        train_model(
            model=model,
            data_dir=self.state.data_dir,
            epochs=5,  # Quick retrain
            batch_size=16,
            lr=0.0005,
            device=self.device,
            save_path=self.state.model_path,
            multi_label=self.state.multi_label,
        )

        # Export to ONNX
        from .model import ScreenClassifier
        classifier = ScreenClassifier(
            classes=classes,
            weights_path=self.state.model_path,
            device="cpu",
            multi_label=self.state.multi_label,
        )
        onnx_path = self.state.model_path.with_suffix(".onnx")
        classifier.export_onnx(onnx_path)

        # Update classes file
        classes_file = self.state.model_path.with_suffix(".classes")
        mode_marker = "# multi-label\n" if self.state.multi_label else ""
        classes_file.write_text(mode_marker + "\n".join(classes))

        print(f"Exported: {onnx_path}")

    async def _send_state(self, websocket):
        """Send current daemon state to client."""
        await websocket.send(json.dumps({
            "type": "state",
            "total_frames": self.state.total_frames,
            "frames_since_retrain": self.state.frames_since_retrain,
            "retrain_threshold": self.state.retrain_threshold,
            "trust_score": self.state.trust_score,
            "is_training": self.state.is_training,
            "classes": sorted(self.state.classes),
            "model_path": str(self.state.model_path),
        }))

    async def _broadcast(self, message):
        """Broadcast message to all connected clients."""
        if not self.clients:
            return
        msg = json.dumps(message)
        await asyncio.gather(
            *[client.send(msg) for client in self.clients],
            return_exceptions=True,
        )

    async def run(self):
        """Run the WebSocket server."""
        if websockets is None:
            print("ERROR: websockets not installed. Run: pip install websockets")
            return

        print(f"Training daemon starting on ws://{self.host}:{self.port}")
        print(f"Model: {self.state.model_path}")
        print(f"Data: {self.state.data_dir}")
        print(f"Retrain every {self.state.retrain_threshold} frames")
        print(f"Device: {self.device}")
        print()

        async with websockets.serve(self.handle_client, self.host, self.port):
            await asyncio.Future()  # Run forever


def run_daemon(
    model_path: Path,
    data_dir: Path,
    host: str = "127.0.0.1",
    port: int = 9998,
    retrain_threshold: int = 50,
    device: str = "cpu",
    category: str = "a game",
    suggest_prompt: str | None = None,
):
    """Entry point for running the daemon."""
    daemon = TrainingDaemon(
        model_path=model_path,
        data_dir=data_dir,
        host=host,
        port=port,
        retrain_threshold=retrain_threshold,
        device=device,
        category=category,
        suggest_prompt=suggest_prompt,
    )
    asyncio.run(daemon.run())
