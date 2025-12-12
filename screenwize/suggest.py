"""VLM-based label suggestion using Moondream."""

import os
import warnings
from pathlib import Path

# Suppress HF spam
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
warnings.filterwarnings("ignore", message=".*huggingface.*")
warnings.filterwarnings("ignore", message=".*Xet Storage.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*deprecated.*")

import torch
from PIL import Image


class LabelSuggester:
    """Uses Moondream VLM to suggest labels for frames."""

    def __init__(
        self,
        category: str,
        device: str | None = None,
    ):
        self.category = category

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        self.tokenizer = None

    def load(self):
        """Load the Moondream model (from local HF cache)."""
        if self.model is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading Moondream on {self.device}...")
        model_id = "vikhyatk/moondream2"

        # Try local first, fall back to download if needed
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True, local_files_only=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map={"": self.device},
                local_files_only=True,
            )
        except OSError:
            print("  Model not in cache, downloading...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map={"": self.device},
            )

        self.model.eval()
        print("Moondream loaded.")

    def suggest(self, image: Image.Image, prompt: str | None = None) -> str:
        """Get label suggestions for an image."""
        self.load()

        if prompt is None:
            prompt = (
                f"In {self.category}, what's happening in this screenshot? "
                "List the key elements: game state, enemies, location, or activity. "
                "Be brief and specific."
            )

        enc_image = self.model.encode_image(image)
        response = self.model.answer_question(enc_image, prompt, self.tokenizer)
        return response

    def point(self, image: Image.Image, query: str) -> list[dict]:
        """Get bounding boxes for objects matching the query."""
        self.load()

        # Moondream2 supports pointing/localization
        prompt = f"Point to {query}"
        enc_image = self.model.encode_image(image)
        response = self.model.answer_question(enc_image, prompt, self.tokenizer)
        return response

    def suggest_batch(
        self,
        images: list[Image.Image],
        prompt: str | None = None,
        progress: bool = True,
    ) -> list[str]:
        """Get label suggestions for multiple images."""
        self.load()
        results = []

        for i, img in enumerate(images):
            if progress:
                print(f"Processing {i + 1}/{len(images)}...", end="\r")
            results.append(self.suggest(img, prompt))

        if progress:
            print()

        return results

    def suggest_from_paths(
        self,
        paths: list[Path],
        prompt: str | None = None,
        progress: bool = True,
    ) -> dict[Path, str]:
        """Get label suggestions for images at given paths."""
        results = {}

        for i, path in enumerate(paths):
            if progress:
                print(f"Processing {i + 1}/{len(paths)}: {path.name}", end="\r")
            try:
                img = Image.open(path).convert("RGB")
                results[path] = self.suggest(img, prompt)
            except Exception as e:
                results[path] = f"ERROR: {e}"

        if progress:
            print()

        return results


def suggest_labels(
    category: str,
    image_dir: Path,
    limit: int | None = None,
    prompt: str | None = None,
) -> dict[Path, str]:
    """Suggest labels for unlabeled images in a directory."""
    suggester = LabelSuggester(category)

    patterns = ["*.png", "*.jpg", "*.jpeg"]
    images = []
    for pattern in patterns:
        images.extend(image_dir.glob(pattern))

    if not images:
        print(f"No images found in {image_dir}")
        return {}

    images.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    if limit:
        images = images[:limit]

    print(f"Found {len(images)} images to analyze")

    return suggester.suggest_from_paths(images, prompt)


def interactive_suggest(
    category: str,
    image_dir: Path,
    output_csv: Path | None = None,
):
    """Interactively review and confirm label suggestions."""
    import csv

    suggester = LabelSuggester(category)
    suggester.load()

    patterns = ["*.png", "*.jpg", "*.jpeg"]
    images = []
    for pattern in patterns:
        images.extend(image_dir.glob(pattern))

    if not images:
        print(f"No images found in {image_dir}")
        return

    images.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    print(f"Found {len(images)} images")

    results = []

    for i, path in enumerate(images):
        print(f"\n[{i + 1}/{len(images)}] {path.name}")

        try:
            img = Image.open(path).convert("RGB")
            suggestion = suggester.suggest(img)
            print(f"Suggestion: {suggestion}")

            response = input("Labels (comma-sep), 's' to skip, 'q' to quit: ").strip()

            if response.lower() == "q":
                break
            elif response.lower() == "s":
                continue
            elif response:
                labels = [l.strip() for l in response.split(",")]
                results.append((path.name, labels, suggestion))
                print(f"  -> Saved: {labels}")

        except Exception as e:
            print(f"Error: {e}")

    if results and output_csv:
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "labels", "suggestion"])
            for filename, labels, suggestion in results:
                writer.writerow([filename, ",".join(labels), suggestion])
        print(f"\nSaved {len(results)} labels to {output_csv}")

    return results
