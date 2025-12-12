#!/usr/bin/env python3
"""One-time conversion script: Moondream → standalone PyTorch.

Moondream2 doesn't export cleanly to ONNX due to its dynamic KV cache.
Instead, we save it as a self-contained PyTorch model that doesn't need
HuggingFace at runtime.

Usage:
    python scripts/convert_moondream.py --output models/moondream

After running this, you can uninstall HF dependencies.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch


def export_moondream(output_dir: Path, device: str = "cpu"):
    """Export Moondream to standalone format."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    model_id = "vikhyatk/moondream2"

    print("Loading Moondream from HuggingFace...")
    print("(This is the last time you'll need HF, I promise)")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()

    print(f"Model loaded. Exporting to {output_dir}...")

    # Save tokenizer files (we only need vocab for inference)
    tokenizer.save_pretrained(output_dir / "tokenizer")
    print("  Saved tokenizer")

    # Get the inner moondream model
    if hasattr(model, 'model'):
        md = model.model
    else:
        md = model

    # Save the entire model state dict
    print("  Saving model weights...")
    torch.save(md.state_dict(), output_dir / "moondream.pt")
    print(f"    Saved {sum(p.numel() for p in md.parameters()) / 1e9:.2f}B parameters")

    # Also copy the model code from HF cache so we can load it without HF
    print("  Copying model code...")
    hf_cache = Path.home() / ".cache" / "huggingface" / "modules" / "transformers_modules" / "vikhyatk" / "moondream2"

    # Find the latest version
    if hf_cache.exists():
        versions = [d for d in hf_cache.iterdir() if d.is_dir()]
        if versions:
            latest = max(versions, key=lambda x: x.stat().st_mtime)
            code_dir = output_dir / "code"
            code_dir.mkdir(exist_ok=True)

            # Copy Python files
            for py_file in latest.glob("*.py"):
                shutil.copy(py_file, code_dir / py_file.name)
            print(f"    Copied model code from {latest.name}")

    # Save config
    config = {
        "model_id": model_id,
        "image_size": 384,
        "vocab_size": len(tokenizer),
        "max_length": 512,
        "torch_dtype": "float32",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    print("  Saved config")

    print(f"\nExport complete! Files saved to {output_dir}/")
    print(f"  - moondream.pt ({(output_dir / 'moondream.pt').stat().st_size / 1e9:.2f} GB)")
    print(f"  - tokenizer/")
    print(f"  - code/")
    print(f"  - config.json")
    print("\nYou can now uninstall HF dependencies:")
    print("  pip uninstall transformers huggingface-hub accelerate einops tokenizers safetensors")


def main():
    parser = argparse.ArgumentParser(description="Export Moondream to standalone format")
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("models/moondream"),
        help="Output directory",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for loading (cpu recommended for export)",
    )
    args = parser.parse_args()

    export_moondream(args.output, args.device)


if __name__ == "__main__":
    main()
