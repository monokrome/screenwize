"""Command-line interface for screenwize."""

import argparse
import time
from pathlib import Path

from PIL import Image

from .capture import ScreenCapture
from .model import ScreenClassifier


def cmd_capture(args):
    """Run capture mode with hotkey labeling."""
    from .labeler import HotkeyLabeler

    data_dir = Path(args.output)
    data_dir.mkdir(parents=True, exist_ok=True)

    labeler = HotkeyLabeler()

    # Parse label configs from args
    for binding in args.labels:
        key, label = binding.split("=", 1)
        labeler.add_label(key, label)

    if not labeler.configs:
        # Default labels
        labeler.add_label("f1", "gameplay", "Normal gameplay")
        labeler.add_label("f2", "menu", "Menu screen")
        labeler.add_label("f3", "inventory", "Inventory open")
        labeler.add_label("f4", "death", "Death screen")
        labeler.add_label("f5", "boss", "Boss fight")
        labeler.add_label("f6", "loading", "Loading screen")

    current_label = [None]  # Mutable container for closure

    def on_label(label: str):
        current_label[0] = label
        print(f"  → Label set: {label}")

    labeler.on_label = on_label
    labeler.print_bindings()
    print(f"\nSaving frames to: {data_dir}")
    print("Press Ctrl+C to stop\n")

    with labeler, ScreenCapture(resize=(224, 224)) as capture:
        frame_count = 0
        try:
            while True:
                frame = capture.grab()

                if current_label[0]:
                    frame.label = current_label[0]
                    path = frame.save(data_dir)
                    frame_count += 1
                    print(f"[{frame_count}] Saved: {path.name}")
                    current_label[0] = None  # Reset after saving

                time.sleep(1 / args.fps)

        except KeyboardInterrupt:
            print(f"\nCaptured {frame_count} labeled frames")


def cmd_live(args):
    """Live capture while gaming - two-phase: arm then label."""
    import csv
    from pynput import keyboard

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)
    manifest_path = output_dir / "labels.csv"

    # Parse label bindings
    label_keys = {}
    for binding in args.labels:
        key, label = binding.split("=", 1)
        label_keys[key.lower()] = label

    if not label_keys:
        label_keys = {
            "a": "gameplay", "s": "menu", "d": "inventory", "f": "orbit",
            "g": "guardian_down", "h": "loading", "j": "boss", "k": "dps",
            "l": "adds", "e": "loot",
        }

    # State machine
    armed = [False]
    pressed_labels = set()
    held_keys = set()
    frame_count = [0]
    alt_held = [False]
    shift_held = [False]
    new_label_mode = [False]
    new_label_buffer = [""]

    def normalize_key(key):
        try:
            return key.char.lower() if hasattr(key, 'char') and key.char else None
        except AttributeError:
            return None

    def on_press(key):
        # Track modifiers
        if key == keyboard.Key.alt_l or key == keyboard.Key.alt_r:
            alt_held[0] = True
        if key == keyboard.Key.shift_l or key == keyboard.Key.shift_r:
            shift_held[0] = True

        k = normalize_key(key)

        # New label mode: type a new label name
        if new_label_mode[0]:
            if key == keyboard.Key.enter:
                if new_label_buffer[0]:
                    pressed_labels.add(new_label_buffer[0])
                    # Also add to label_keys for this session
                    label_keys[new_label_buffer[0][0]] = new_label_buffer[0]
                    print(f"\r*** NEW LABEL: [{new_label_buffer[0]}] - press Enter to capture, or add more labels ***" + " " * 10, end="", flush=True)
                new_label_mode[0] = False
                new_label_buffer[0] = ""
                armed[0] = True  # Stay armed to capture or add more
            elif key == keyboard.Key.backspace:
                new_label_buffer[0] = new_label_buffer[0][:-1]
                print(f"\r*** TYPE NEW LABEL: {new_label_buffer[0]}_ ***" + " " * 20, end="", flush=True)
            elif key == keyboard.Key.escape:
                new_label_mode[0] = False
                new_label_buffer[0] = ""
                armed[0] = False
                pressed_labels.clear()
                print("\r*** Cancelled ***" + " " * 40, end="", flush=True)
            elif k:
                new_label_buffer[0] += k
                print(f"\r*** TYPE NEW LABEL: {new_label_buffer[0]}_ ***" + " " * 20, end="", flush=True)
            return

        # ALT+SHIFT+L = new label mode (capture frame and prompt for label name)
        if alt_held[0] and shift_held[0] and k == 'l':
            new_label_mode[0] = True
            new_label_buffer[0] = ""
            pressed_labels.clear()
            print("\r*** TYPE NEW LABEL: _ ***" + " " * 40, end="", flush=True)
            return

        # ALT+L (no shift) = normal arm trigger
        if alt_held[0] and not shift_held[0] and k == 'l':
            if not armed[0]:
                armed[0] = True
                pressed_labels.clear()
                print("\r*** ARMED - press label keys, release to capture ***", end="", flush=True)
            return

        # If armed, track label keys
        if armed[0] and k and k in label_keys:
            held_keys.add(k)
            pressed_labels.add(label_keys[k])
            labels_str = ", ".join(sorted(pressed_labels))
            print(f"\r*** ARMED [{labels_str}] ***" + " " * 20, end="", flush=True)

    def on_release(key):
        # Track modifiers
        if key == keyboard.Key.alt_l or key == keyboard.Key.alt_r:
            alt_held[0] = False
        if key == keyboard.Key.shift_l or key == keyboard.Key.shift_r:
            shift_held[0] = False

        k = normalize_key(key)
        if k:
            held_keys.discard(k)

        # If armed and all label keys released, capture!
        if armed[0] and pressed_labels and not held_keys and not new_label_mode[0]:
            armed[0] = False
            return "CAPTURE"

    print("Live capture mode")
    print("=" * 50)
    print("Label keys:")
    for k, v in sorted(label_keys.items()):
        print(f"  [{k}] → {v}")
    print(f"\nTriggers:")
    print(f"  ALT+L         = arm, then press labels, release to capture")
    print(f"  ALT+SHIFT+L   = type a new label name, Enter to add")
    print(f"\nOutput: {manifest_path}")
    print("=" * 50)
    print("\nCtrl+C to stop.\n")

    # Load existing count
    if manifest_path.exists():
        with open(manifest_path) as f:
            frame_count[0] = sum(1 for _ in f) - 1  # minus header

    from .capture import ScreenCapture

    capture_now = [False]

    def on_release_wrapper(key):
        result = on_release(key)
        if result == "CAPTURE":
            capture_now[0] = True

    with keyboard.Listener(on_press=on_press, on_release=on_release_wrapper) as listener:
        with open(manifest_path, "a", newline="") as f:
            writer = csv.writer(f)
            if frame_count[0] == 0:
                writer.writerow(["filename", "labels"])

            with ScreenCapture() as capture:
                try:
                    while listener.running:
                        if capture_now[0] and pressed_labels:
                            frame = capture.grab()
                            filename = f"live_{frame_count[0]:05d}.png"
                            frame.image.save(images_dir / filename)
                            labels_str = ",".join(sorted(pressed_labels))
                            writer.writerow([filename, labels_str])
                            f.flush()
                            frame_count[0] += 1
                            print(f"\r[{frame_count[0]}] Captured: [{labels_str}]" + " " * 30)
                            pressed_labels.clear()
                            capture_now[0] = False
                        time.sleep(0.01)
                except KeyboardInterrupt:
                    print(f"\n\nCaptured {frame_count[0]} frames → {manifest_path}")


def cmd_active(args):
    """Active learning - play and train simultaneously."""
    import csv
    import cv2
    import numpy as np
    import random
    import threading
    from pynput import keyboard

    weights_path = Path(args.model)
    classes_file = weights_path.with_suffix(".classes")
    data_dir = Path(args.data)
    data_dir.mkdir(parents=True, exist_ok=True)
    images_dir = data_dir / "images"
    images_dir.mkdir(exist_ok=True)
    manifest_path = data_dir / "labels.csv"

    if not classes_file.exists():
        print(f"Classes file not found: {classes_file}")
        return

    # Load classes and model
    content = classes_file.read_text().strip()
    lines = content.split("\n")
    multi_label = lines[0] == "# multi-label"
    known_labels = set(l for l in lines if not l.startswith("#"))

    classifier = ScreenClassifier(
        classes=list(known_labels),
        weights_path=weights_path,
        device="cuda" if args.gpu else "cpu",
        multi_label=multi_label,
        threshold=args.threshold,
    )

    # Trust system state
    trust_score = [0.0]
    consecutive_correct = [0]
    consecutive_wrong = [0]
    frames_since_retrain = [0]
    pending_frames = []

    # Keyboard state
    awaiting_response = [False]
    response = [None]  # 'y', 'n', or label string
    new_label_buffer = [""]
    typing_mode = [False]
    alt_held = [False]
    shift_held = [False]

    def on_press(key):
        # Track modifiers
        if key == keyboard.Key.alt_l or key == keyboard.Key.alt_r:
            alt_held[0] = True
        if key == keyboard.Key.shift_l or key == keyboard.Key.shift_r:
            shift_held[0] = True

        if not awaiting_response[0]:
            return

        try:
            char = key.char.lower() if hasattr(key, 'char') and key.char else None
        except AttributeError:
            char = None

        if typing_mode[0]:
            if key == keyboard.Key.enter:
                if new_label_buffer[0]:
                    response[0] = ("new", new_label_buffer[0])
                typing_mode[0] = False
                new_label_buffer[0] = ""
            elif key == keyboard.Key.backspace:
                new_label_buffer[0] = new_label_buffer[0][:-1]
            elif char:
                new_label_buffer[0] += char
            return

        # Y/N require ALT+SHIFT to prevent false positives while gaming
        if alt_held[0] and shift_held[0] and char == 'y':
            response[0] = ("correct", None)
        elif alt_held[0] and shift_held[0] and char == 'n':
            response[0] = ("wrong", None)
        elif char == '/':
            typing_mode[0] = True
            new_label_buffer[0] = ""
        elif char and char in "asdfghjkle":
            # Quick label correction (still works without modifiers for speed)
            label_map = {
                "a": "gameplay", "s": "menu", "d": "inventory", "f": "orbit",
                "g": "guardian_down", "h": "loading", "j": "boss", "k": "dps",
                "l": "adds", "e": "loot",
            }
            if char in label_map:
                response[0] = ("label", label_map[char])

    def on_release(key):
        if key == keyboard.Key.alt_l or key == keyboard.Key.alt_r:
            alt_held[0] = False
        if key == keyboard.Key.shift_l or key == keyboard.Key.shift_r:
            shift_held[0] = False

    # Count existing frames
    frame_count = [0]
    if manifest_path.exists():
        with open(manifest_path) as f:
            frame_count[0] = sum(1 for _ in f) - 1

    print("Active Learning Mode")
    print("=" * 60)
    print(f"Model: {weights_path}")
    print(f"Trust: {trust_score[0]:.0%} (starts at 0, builds with correct answers)")
    print(f"Data: {manifest_path}")
    print("=" * 60)
    print("\nWhen prompted:")
    print("  [ALT+SHIFT+Y] = prediction correct")
    print("  [ALT+SHIFT+N] = prediction wrong (discards frame)")
    print("  [a-l] = quick-correct with that label")
    print("  [/] = type new label, Enter to confirm")
    print("\nCtrl+C to stop.\n")

    cv2.namedWindow("Active", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Active", cv2.WND_PROP_TOPMOST, 1)

    def should_check_in():
        # Adaptive rate: low trust = always ask, high trust = 10% ask
        base_rate = 1.0 - (trust_score[0] * 0.9)
        return random.random() < base_rate

    def update_trust(correct: bool):
        if correct:
            trust_score[0] = min(1.0, trust_score[0] + 0.02)
            consecutive_correct[0] += 1
            consecutive_wrong[0] = 0
        else:
            trust_score[0] = max(0.0, trust_score[0] - 0.1)
            consecutive_wrong[0] += 1
            consecutive_correct[0] = 0

    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        with ScreenCapture(resize=(224, 224)) as capture:
            with open(manifest_path, "a", newline="") as f:
                writer = csv.writer(f)
                if frame_count[0] == 0:
                    writer.writerow(["filename", "labels"])

                try:
                    while listener.running:
                        frame = capture.grab()
                        predicted, all_probs = classifier.predict(frame.image)

                        # Get top confidence
                        if predicted:
                            top_conf = max(all_probs[p] for p in predicted)
                            labels_str = ", ".join(predicted)
                        else:
                            top_conf = 0
                            labels_str = "(none)"

                        # Decide: check-in or autonomous
                        check_in = should_check_in()
                        can_self_train = trust_score[0] > 0.7 and top_conf > 0.9

                        # Build overlay
                        img = cv2.cvtColor(np.array(frame.image), cv2.COLOR_RGB2BGR)
                        img = cv2.resize(img, (448, 448))

                        # Status bar
                        trust_pct = f"Trust: {trust_score[0]:.0%}"
                        cv2.putText(img, trust_pct, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                        cv2.putText(img, f"Frames: {frame_count[0]}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                        # Prediction
                        cv2.putText(img, f"[{labels_str}] {top_conf:.0%}", (10, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                        if check_in and predicted:
                            # Ask human
                            cv2.putText(img, "ALT+SHIFT+[Y/N] or label key", (10, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                            cv2.imshow("Active", img)
                            cv2.waitKey(1)

                            awaiting_response[0] = True
                            response[0] = None

                            # Wait for response (with timeout)
                            start = time.time()
                            while response[0] is None and (time.time() - start) < 5:
                                cv2.waitKey(50)
                                if typing_mode[0]:
                                    # Show typing buffer
                                    img_copy = img.copy()
                                    cv2.putText(img_copy, f"New label: {new_label_buffer[0]}_", (10, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                                    cv2.imshow("Active", img_copy)

                            awaiting_response[0] = False

                            if response[0]:
                                action, value = response[0]
                                if action == "correct":
                                    # Save frame with predicted labels
                                    filename = f"active_{frame_count[0]:05d}.png"
                                    frame.image.save(images_dir / filename)
                                    writer.writerow([filename, ",".join(predicted)])
                                    f.flush()
                                    frame_count[0] += 1
                                    frames_since_retrain[0] += 1
                                    update_trust(True)
                                    print(f"\r✓ [{labels_str}] trust={trust_score[0]:.0%}" + " " * 20)
                                elif action == "wrong":
                                    update_trust(False)
                                    print(f"\r✗ Discarded, trust={trust_score[0]:.0%}" + " " * 20)
                                elif action == "label":
                                    # Single label correction
                                    filename = f"active_{frame_count[0]:05d}.png"
                                    frame.image.save(images_dir / filename)
                                    writer.writerow([filename, value])
                                    f.flush()
                                    frame_count[0] += 1
                                    frames_since_retrain[0] += 1
                                    update_trust(False)  # Correction means prediction was wrong
                                    known_labels.add(value)
                                    print(f"\r→ Corrected to [{value}] trust={trust_score[0]:.0%}" + " " * 20)
                                elif action == "new":
                                    # New label
                                    filename = f"active_{frame_count[0]:05d}.png"
                                    frame.image.save(images_dir / filename)
                                    writer.writerow([filename, value])
                                    f.flush()
                                    frame_count[0] += 1
                                    frames_since_retrain[0] += 1
                                    known_labels.add(value)
                                    print(f"\r+ New label [{value}]" + " " * 20)
                            else:
                                print(f"\r⏱ Timeout, skipped" + " " * 20)

                        elif can_self_train and predicted:
                            # Autonomous: high trust + high confidence
                            filename = f"active_{frame_count[0]:05d}.png"
                            frame.image.save(images_dir / filename)
                            writer.writerow([filename, ",".join(predicted)])
                            f.flush()
                            frame_count[0] += 1
                            frames_since_retrain[0] += 1
                            cv2.putText(img, "AUTO-SAVED", (350, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                            cv2.imshow("Active", img)
                        else:
                            cv2.imshow("Active", img)

                        cv2.waitKey(1)
                        time.sleep(1 / args.fps)

                except KeyboardInterrupt:
                    pass
                finally:
                    cv2.destroyAllWindows()

    print(f"\n\nSession complete:")
    print(f"  Frames collected: {frame_count[0]}")
    print(f"  Final trust: {trust_score[0]:.0%}")
    print(f"  Labels: {', '.join(sorted(known_labels))}")


def cmd_daemon(args):
    """Run training daemon for Rust overlay IPC."""
    from .daemon import run_daemon

    run_daemon(
        model_path=Path(args.model),
        data_dir=Path(args.data),
        host=args.host,
        port=args.port,
        retrain_threshold=args.retrain_every,
        device="cuda" if args.gpu else "cpu",
        category=args.category,
        suggest_prompt=args.suggest_prompt,
    )


def cmd_train(args):
    """Train model on labeled data."""
    import csv
    from .trainer import train_model, MultiLabelDataset
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

    data_dir = Path(args.data)
    output = Path(args.output)
    multi_label = args.multi_label

    # Discover classes
    if multi_label:
        manifest_path = data_dir / "labels.csv"
        if not manifest_path.exists():
            print(f"No labels.csv found in {data_dir}")
            return
        all_labels = set()
        with open(manifest_path) as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    labels = [l.strip() for l in row[1].split(",") if l.strip()]
                    all_labels.update(labels)
        classes = sorted(all_labels)
    else:
        classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])

    if not classes:
        print(f"No classes found in {data_dir}")
        return

    print(f"Classes ({len(classes)}): {classes}")
    print(f"Mode: {'multi-label' if multi_label else 'single-label'}")

    # Create model
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    import torch.nn as nn
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(classes))

    device = "cuda" if args.gpu else "cpu"
    print(f"Training on {device}")

    train_model(
        model=model,
        data_dir=data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        save_path=output,
        multi_label=multi_label,
    )

    # Save class names and mode alongside model
    classes_file = output.with_suffix(".classes")
    mode_marker = "# multi-label\n" if multi_label else ""
    classes_file.write_text(mode_marker + "\n".join(classes))
    print(f"Classes saved to {classes_file}")


def cmd_watch(args):
    """Run real-time inference."""
    import cv2
    import numpy as np

    weights_path = Path(args.model)
    classes_file = weights_path.with_suffix(".classes")

    if not classes_file.exists():
        print(f"Classes file not found: {classes_file}")
        return

    # Parse classes file, check for multi-label marker
    content = classes_file.read_text().strip()
    lines = content.split("\n")
    multi_label = lines[0] == "# multi-label"
    classes = [l for l in lines if not l.startswith("#")]

    device = "cuda" if args.gpu else "cpu"

    classifier = ScreenClassifier(
        classes=classes,
        weights_path=weights_path,
        device=device,
        multi_label=multi_label,
        threshold=args.threshold,
    )
    print(f"Loaded model with {len(classes)} classes")
    print(f"Mode: {'multi-label' if multi_label else 'single-label'}")
    print(f"Running on {device}")
    print("Press Ctrl+C to stop (or 'q' in window)\n")

    if args.show:
        cv2.namedWindow("Watch", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Watch", cv2.WND_PROP_TOPMOST, 1)

    with ScreenCapture(resize=(224, 224)) as capture:
        try:
            while True:
                frame = capture.grab()
                predicted, all_probs = classifier.predict(frame.image)

                if multi_label:
                    labels = ", ".join(f"{p}({all_probs[p]:.0%})" for p in predicted) if predicted else "(none)"
                else:
                    pred = predicted[0] if predicted else "?"
                    conf = all_probs.get(pred, 0)
                    labels = f"{pred}({conf:.0%})"

                if args.show:
                    # Convert PIL to CV2 and show with overlay
                    img = cv2.cvtColor(np.array(frame.image), cv2.COLOR_RGB2BGR)
                    img = cv2.resize(img, (448, 448))
                    cv2.putText(img, labels, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.imshow("Watch", img)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                else:
                    if predicted:
                        print(f"[{labels}]")

                time.sleep(1 / args.fps)

        except KeyboardInterrupt:
            print("\nStopped")
        finally:
            if args.show:
                cv2.destroyAllWindows()


def cmd_export(args):
    """Export model to ONNX format."""
    weights_path = Path(args.model)
    classes_file = weights_path.with_suffix(".classes")

    if not classes_file.exists():
        print(f"Classes file not found: {classes_file}")
        return

    # Parse classes file, preserving multi-label marker
    content = classes_file.read_text().strip()
    lines = content.split("\n")
    multi_label = lines[0] == "# multi-label"
    classes = [l for l in lines if not l.startswith("#")]

    classifier = ScreenClassifier(
        classes=classes,
        weights_path=weights_path,
        device="cpu",
        multi_label=multi_label,
    )

    output = Path(args.output) if args.output else weights_path.with_suffix(".onnx")
    classifier.export_onnx(output)

    # Copy classes file alongside ONNX model (preserve original content)
    onnx_classes = output.with_suffix(".classes")
    onnx_classes.write_text(content)

    print(f"Exported: {output}")
    print(f"Classes: {onnx_classes}")
    print(f"Mode: {'multi-label' if multi_label else 'single-label'}")


def cmd_extract(args):
    """Extract frames from video files."""
    import glob

    try:
        from decord import VideoReader, cpu
    except ImportError:
        print("Install video support: pip install screenwize[video]")
        return

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Expand glob patterns (Windows doesn't do this automatically)
    video_files = []
    for pattern in args.videos:
        expanded = glob.glob(pattern)
        if expanded:
            video_files.extend(expanded)
        elif Path(pattern).exists():
            video_files.append(pattern)
        else:
            print(f"No matches: {pattern}")

    if not video_files:
        print("No video files found")
        return

    print(f"Found {len(video_files)} video(s)")

    for video_path in video_files:
        video_path = Path(video_path)

        print(f"Processing: {video_path.name}")
        vr = VideoReader(str(video_path), ctx=cpu(0))

        video_fps = vr.get_avg_fps()
        total_frames = len(vr)
        frame_interval = int(video_fps / args.fps)

        if frame_interval < 1:
            frame_interval = 1

        extracted = 0
        for i in range(0, total_frames, frame_interval):
            frame = vr[i].asnumpy()
            img = Image.fromarray(frame)

            if args.resize:
                img = img.resize((args.resize, args.resize), Image.LANCZOS)

            timestamp = i / video_fps
            filename = f"{video_path.stem}_{timestamp:.2f}s.png"
            img.save(output_dir / filename)
            extracted += 1

            if extracted % 100 == 0:
                print(f"  Extracted {extracted} frames...")

        print(f"  Done: {extracted} frames")


def cmd_label(args):
    """Interactive labeling of extracted frames (multi-label support)."""
    import csv
    import cv2
    from .labeler import HotkeyLabeler

    frames_dir = Path(args.frames)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(frames_dir.glob("*.png"))
    if not frames:
        print(f"No frames found in {frames_dir}")
        return

    labeler = HotkeyLabeler()
    for binding in args.labels:
        key, label = binding.split("=", 1)
        labeler.add_label(key, label)

    if not labeler.configs:
        labeler.add_label("a", "gameplay")
        labeler.add_label("s", "menu")
        labeler.add_label("d", "inventory")
        labeler.add_label("f", "orbit")
        labeler.add_label("g", "guardian_down")
        labeler.add_label("h", "loading")
        labeler.add_label("j", "boss")
        labeler.add_label("k", "dps")
        labeler.add_label("l", "adds")
        labeler.add_label("e", "loot")

    # Special keys for control
    labeler.add_label("space", "__confirm__")
    labeler.add_label("tab", "__skip__")
    labeler.add_label("backspace", "__undo__")

    current_labels = []
    action = [None]

    def on_label(label: str):
        if label == "__confirm__":
            action[0] = "confirm"
        elif label == "__skip__":
            action[0] = "skip"
        elif label == "__undo__":
            action[0] = "undo"
        elif label not in current_labels:
            current_labels.append(label)

    labeler.on_label = on_label

    def print_help():
        print("\n" + "=" * 60)
        labeler.print_bindings()
        print("\nControls: [space] confirm, [tab] skip, [backspace] clear")
        print("=" * 60)

    print_help()
    print(f"\nLabeling {len(frames)} frames\n")

    # Manifest file for multi-label data
    manifest_path = output_dir / "labels.csv"
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)

    # Load existing manifest if resuming
    existing = {}
    if manifest_path.exists():
        with open(manifest_path) as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if row:
                    existing[row[0]] = row[1:]

    # Track skipped frames to avoid re-showing
    skipped_path = output_dir / ".skipped"
    skipped = set()
    if skipped_path.exists():
        skipped = set(skipped_path.read_text().strip().split("\n"))

    cv2.namedWindow("Label", cv2.WINDOW_NORMAL)
    labeled_count = 0
    frames_since_help = 0

    with labeler, open(manifest_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "labels"])

        # Write existing entries first
        for filename, labels in existing.items():
            writer.writerow([filename, ",".join(labels)])

        try:
            for i, frame_path in enumerate(frames):
                # Skip already labeled or skipped
                if frame_path.name in existing or frame_path.name in skipped:
                    continue

                # Reprint help every 15 frames
                frames_since_help += 1
                if frames_since_help >= 15:
                    print_help()
                    frames_since_help = 0

                img = cv2.imread(str(frame_path))
                cv2.imshow("Label", img)
                cv2.waitKey(1)

                current_labels.clear()
                action[0] = None
                prev_len = 0

                while action[0] not in ("confirm", "skip"):
                    cv2.waitKey(10)
                    if action[0] == "undo":
                        current_labels.clear()
                        action[0] = None
                    # Update display when labels change
                    if len(current_labels) != prev_len:
                        labels_str = ", ".join(current_labels) if current_labels else ""
                        print(f"\r[{i+1}/{len(frames)}] [{labels_str}]" + " " * 40, end="", flush=True)
                        prev_len = len(current_labels)

                if action[0] == "skip" or not current_labels:
                    skipped.add(frame_path.name)
                    print(f"\r[{i+1}/{len(frames)}] → skipped" + " " * 50)
                    continue

                # Save image and record labels
                pil_img = Image.open(frame_path)
                pil_img.save(images_dir / frame_path.name)
                writer.writerow([frame_path.name, ",".join(current_labels)])
                f.flush()
                labeled_count += 1
                print(f"\r[{i+1}/{len(frames)}] → [{', '.join(current_labels)}]" + " " * 30)

        finally:
            cv2.destroyAllWindows()
            # Save skipped frames
            if skipped:
                skipped_path.write_text("\n".join(sorted(skipped)))

    print(f"\nLabeled {labeled_count} frames → {manifest_path}")


def cmd_suggest(args):
    """Use VLM to suggest labels for frames."""
    from .suggest import suggest_labels, interactive_suggest

    image_dir = Path(args.frames)
    if not image_dir.exists():
        print(f"Directory not found: {image_dir}")
        return

    if args.interactive:
        # Interactive mode: review suggestions one by one
        output_csv = Path(args.output) if args.output else image_dir / "suggestions.csv"
        interactive_suggest(args.category, image_dir, output_csv)
    else:
        # Batch mode: process all and print
        results = suggest_labels(
            category=args.category,
            image_dir=image_dir,
            limit=args.limit,
            prompt=args.prompt,
        )

        if args.output:
            import csv
            output_path = Path(args.output)
            with open(output_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["filename", "suggestion"])
                for path, suggestion in results.items():
                    writer.writerow([path.name, suggestion])
            print(f"\nSaved {len(results)} suggestions to {output_path}")
        else:
            print("\nResults:")
            print("-" * 60)
            for path, suggestion in results.items():
                print(f"{path.name}:")
                print(f"  {suggestion}\n")


def cmd_review(args):
    """Review and edit existing labels."""
    import csv
    import cv2
    from .labeler import HotkeyLabeler

    data_dir = Path(args.data)
    manifest_path = data_dir / "labels.csv"
    images_dir = data_dir / "images"

    if not manifest_path.exists():
        print(f"No labels.csv found in {data_dir}")
        return

    # Load existing labels
    entries = []
    with open(manifest_path) as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) >= 2:
                filename = row[0]
                labels = [l.strip() for l in row[1].split(",") if l.strip()]
                entries.append({"filename": filename, "labels": labels, "deleted": False})

    if not entries:
        print("No labeled entries found")
        return

    # Setup labeler
    labeler = HotkeyLabeler()
    for binding in args.labels:
        key, label = binding.split("=", 1)
        labeler.add_label(key, label)

    if not labeler.configs:
        # Discover labels from existing data
        all_labels = set()
        for entry in entries:
            all_labels.update(entry["labels"])
        for i, label in enumerate(sorted(all_labels)):
            if i < 9:
                labeler.add_label(str(i + 1), label)

    # Control keys
    labeler.add_label("enter", "__next__")
    labeler.add_label("tab", "__prev__")
    labeler.add_label("x", "__delete__")
    labeler.add_label("space", "__save__")
    labeler.add_label("0", "__first__")
    labeler.add_label("$", "__last__")

    action = [None]
    toggled_label = [None]

    def on_label(label: str):
        if label.startswith("__"):
            action[0] = label
        else:
            toggled_label[0] = label

    labeler.on_label = on_label
    labeler.print_bindings()
    print("\nControls: [enter] next, [tab] prev, [0] first, [$] last, [x] delete, [space] save")
    print(f"\nReviewing {len(entries)} labeled frames\n")

    cv2.namedWindow("Review", cv2.WINDOW_NORMAL)
    idx = 0
    modified = False

    with labeler:
        try:
            while True:
                entry = entries[idx]
                img_path = images_dir / entry["filename"]

                if img_path.exists():
                    img = cv2.imread(str(img_path))
                    cv2.imshow("Review", img)
                cv2.waitKey(1)

                status = "[DELETED]" if entry["deleted"] else f"[{','.join(entry['labels'])}]"
                print(f"\r[{idx+1}/{len(entries)}] {entry['filename']}: {status}    ", end="", flush=True)

                action[0] = None
                toggled_label[0] = None

                while action[0] is None and toggled_label[0] is None:
                    cv2.waitKey(10)

                if toggled_label[0]:
                    label = toggled_label[0]
                    if label in entry["labels"]:
                        entry["labels"].remove(label)
                        print(f" -{label}", end="", flush=True)
                    else:
                        entry["labels"].append(label)
                        print(f" +{label}", end="", flush=True)
                    modified = True
                    continue

                if action[0] == "__delete__":
                    entry["deleted"] = not entry["deleted"]
                    modified = True
                    continue

                if action[0] == "__next__":
                    idx = min(idx + 1, len(entries) - 1)
                elif action[0] == "__prev__":
                    idx = max(idx - 1, 0)
                elif action[0] == "__first__":
                    idx = 0
                elif action[0] == "__last__":
                    idx = len(entries) - 1
                elif action[0] == "__save__":
                    break

        finally:
            cv2.destroyAllWindows()

    # Save if modified
    if modified:
        print("\n\nSaving changes...")
        with open(manifest_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "labels"])
            for entry in entries:
                if not entry["deleted"] and entry["labels"]:
                    writer.writerow([entry["filename"], ",".join(entry["labels"])])

        # Remove deleted images
        for entry in entries:
            if entry["deleted"]:
                img_path = images_dir / entry["filename"]
                if img_path.exists():
                    img_path.unlink()

        remaining = sum(1 for e in entries if not e["deleted"] and e["labels"])
        print(f"Saved {remaining} entries")
    else:
        print("\n\nNo changes made")


def main():
    parser = argparse.ArgumentParser(description="Screenwize - Real-time screen classifier")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Capture command
    cap = subparsers.add_parser("capture", help="Capture and label frames")
    cap.add_argument("-o", "--output", default="./data", help="Output directory")
    cap.add_argument("-l", "--labels", nargs="*", default=[], help="Label bindings (e.g., f1=menu)")
    cap.add_argument("--fps", type=float, default=10, help="Capture rate")
    cap.set_defaults(func=cmd_capture)

    # Train command
    train = subparsers.add_parser("train", help="Train classifier")
    train.add_argument("-d", "--data", required=True, help="Training data directory")
    train.add_argument("-o", "--output", default="./model.pt", help="Output model path")
    train.add_argument("--epochs", type=int, default=10, help="Training epochs")
    train.add_argument("--batch-size", type=int, default=32, help="Batch size")
    train.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    train.add_argument("--gpu", action="store_true", help="Use GPU")
    train.add_argument("--multi-label", action="store_true", help="Multi-label classification")
    train.set_defaults(func=cmd_train)

    # Watch command
    watch = subparsers.add_parser("watch", help="Run real-time inference")
    watch.add_argument("-m", "--model", required=True, help="Model path")
    watch.add_argument("--fps", type=float, default=10, help="Inference rate")
    watch.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    watch.add_argument("--gpu", action="store_true", help="Use GPU")
    watch.add_argument("--show", action="store_true", help="Show captured frame with predictions")
    watch.set_defaults(func=cmd_watch)

    # Export command
    export = subparsers.add_parser("export", help="Export model to ONNX")
    export.add_argument("-m", "--model", required=True, help="PyTorch model path")
    export.add_argument("-o", "--output", help="Output ONNX path (default: model.onnx)")
    export.set_defaults(func=cmd_export)

    # Extract command
    extract = subparsers.add_parser("extract", help="Extract frames from videos")
    extract.add_argument("videos", nargs="+", help="Video files to process")
    extract.add_argument("-o", "--output", default="./frames", help="Output directory")
    extract.add_argument("--fps", type=float, default=1, help="Frames per second to extract")
    extract.add_argument("--resize", type=int, help="Resize frames to NxN")
    extract.set_defaults(func=cmd_extract)

    # Label command
    label = subparsers.add_parser("label", help="Label extracted frames")
    label.add_argument("-f", "--frames", required=True, help="Directory with frames")
    label.add_argument("-o", "--output", default="./data", help="Output directory")
    label.add_argument("-l", "--labels", nargs="*", default=[], help="Label bindings")
    label.set_defaults(func=cmd_label)

    # Review command
    review = subparsers.add_parser("review", help="Review and edit existing labels")
    review.add_argument("-d", "--data", default="./data", help="Data directory with labels.csv")
    review.add_argument("-l", "--labels", nargs="*", default=[], help="Label bindings (auto-detected if omitted)")
    review.set_defaults(func=cmd_review)

    # Live capture command
    live = subparsers.add_parser("live", help="Live capture while gaming")
    live.add_argument("-o", "--output", default="./data", help="Output directory")
    live.add_argument("-l", "--labels", nargs="*", default=[], help="Label bindings (e.g., j=boss a=gameplay)")
    live.set_defaults(func=cmd_live)

    # Active learning command
    active = subparsers.add_parser("active", help="Active learning - play and train")
    active.add_argument("-m", "--model", required=True, help="Model path")
    active.add_argument("-d", "--data", default="./data", help="Output directory for new frames")
    active.add_argument("--fps", type=float, default=2, help="Check-in rate (fps)")
    active.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    active.add_argument("--gpu", action="store_true", help="Use GPU")
    active.set_defaults(func=cmd_active)

    # Daemon command (for Rust overlay IPC)
    daemon = subparsers.add_parser("daemon", help="Run training daemon for Rust overlay")
    daemon.add_argument("-m", "--model", required=True, help="Model path (.pt)")
    daemon.add_argument("-d", "--data", default="./data", help="Training data directory")
    daemon.add_argument("-c", "--category", default="a game", help="Category for VLM suggestions")
    daemon.add_argument("--suggest-prompt", help="Custom prompt for VLM suggestions")
    daemon.add_argument("--host", default="127.0.0.1", help="WebSocket host")
    daemon.add_argument("--port", type=int, default=9998, help="WebSocket port")
    daemon.add_argument("--retrain-every", type=int, default=50, help="Retrain after N new frames")
    daemon.add_argument("--gpu", action="store_true", help="Use GPU for training")
    daemon.set_defaults(func=cmd_daemon)

    # Suggest command (VLM-based label discovery)
    suggest = subparsers.add_parser("suggest", help="Use VLM to suggest labels for frames")
    suggest.add_argument("-f", "--frames", required=True, help="Directory with frames to analyze")
    suggest.add_argument("-c", "--category", default="a game", help="Category context (e.g., 'Destiny 2')")
    suggest.add_argument("-o", "--output", help="Output CSV path (default: print to stdout)")
    suggest.add_argument("-n", "--limit", type=int, help="Limit number of frames to process")
    suggest.add_argument("-p", "--prompt", help="Custom prompt for the VLM")
    suggest.add_argument("-i", "--interactive", action="store_true", help="Interactive mode: review each suggestion")
    suggest.set_defaults(func=cmd_suggest)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
