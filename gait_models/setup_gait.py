"""
Setup script to download pre-trained GaitGL and GaitFormer checkpoints.
Run this script once to download the model weights.

Usage:
    python gait_models/setup_gait.py
"""

import os
import sys
import urllib.request

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")

# These are placeholder URLs — replace with actual checkpoint URLs from:
# https://github.com/ShiqiYu/OpenGait or https://huggingface.co/opengait/OpenGait
CHECKPOINTS = {
    "GaitGL_CASIA-B.pt": {
        "url": None,  # Set to actual URL when available
        "size_mb": 150,
        "description": "GaitGL trained on CASIA-B dataset (512-dim embeddings)"
    },
    "GaitFormer_CASIA-B.pt": {
        "url": None,  # Set to actual URL when available
        "size_mb": 100,
        "description": "GaitFormer trained on CASIA-B dataset (256-dim embeddings)"
    }
}


def download_file(url, dest_path, desc=""):
    """Download a file with progress bar."""
    print(f"  Downloading {desc}...")
    try:
        def progress_hook(count, block_size, total_size):
            percent = min(100, int(count * block_size * 100 / total_size))
            bar_len = 40
            filled = int(bar_len * percent / 100)
            bar = "█" * filled + "░" * (bar_len - filled)
            sys.stdout.write(f"\r  [{bar}] {percent}%")
            sys.stdout.flush()

        urllib.request.urlretrieve(url, dest_path, reporthook=progress_hook)
        print(f"\n  ✓ Saved to {dest_path}")
        return True
    except Exception as e:
        print(f"\n  ✗ Download failed: {e}")
        return False


def setup():
    """Download all available checkpoints."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Gait Recognition Model Setup")
    print("=" * 60)
    print(f"  Checkpoint directory: {CHECKPOINT_DIR}")
    print()

    any_downloaded = False

    for filename, info in CHECKPOINTS.items():
        dest = os.path.join(CHECKPOINT_DIR, filename)

        if os.path.exists(dest):
            print(f"  ✓ {filename} already exists ({info['description']})")
            continue

        if info["url"] is None:
            print(f"  ⚠ {filename}: No download URL configured")
            print(f"    → {info['description']}")
            print(f"    → To use pre-trained weights, manually download from OpenGait")
            print(f"    → and place the file at: {dest}")
            print(f"    → The system will work without it (using random-init features)")
            continue

        print(f"  ↓ {filename} (~{info['size_mb']}MB)")
        if download_file(info["url"], dest, filename):
            any_downloaded = True

    print()
    print("-" * 60)

    # Check status
    for filename in CHECKPOINTS:
        dest = os.path.join(CHECKPOINT_DIR, filename)
        status = "✓ Ready" if os.path.exists(dest) else "⚠ Not available (will use random init)"
        print(f"  {filename}: {status}")

    print()
    print("  Note: The gait engine works without pre-trained checkpoints.")
    print("  It uses the model architecture as a feature extractor.")
    print("  For best accuracy, download checkpoints from OpenGait.")
    print("=" * 60)


if __name__ == "__main__":
    setup()
