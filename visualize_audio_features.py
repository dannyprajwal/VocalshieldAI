"""
Generate visualizations (heatmaps, bar charts, line plots) for MFCC, phase, and prosody
features for one or more audio files. Saves PNGs to an output directory.

Usage:
  python visualize_audio_features.py path/to/audio.wav [--output_dir viz_output]
  python visualize_audio_features.py path/to/audio_folder/ [--output_dir viz_output]

Requires: matplotlib, librosa (pip install matplotlib librosa)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Add project root for imports
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from features.mfcc_features import features_from_file, visualize_mfcc_all
from features.phase_features import phase_features_from_file, visualize_phase_all
from features.prosody_features import prosody_from_file, visualize_prosody_all


# Common audio extensions
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def is_audio_file(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_EXTENSIONS


def collect_audio_paths(input_path: str) -> list[Path]:
    """Return list of audio file paths (single file or directory)."""
    p = Path(input_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {input_path}")
    if p.is_file():
        if not is_audio_file(p):
            print(f"Warning: {p} may not be an audio file (extension {p.suffix})")
        return [p]
    return sorted(f for f in p.rglob("*") if f.is_file() and is_audio_file(f))


def visualize_one_audio(audio_path: Path, output_dir: str) -> None:
    """Extract MFCC, phase, prosody and save all visualizations for one file."""
    prefix = audio_path.stem
    print(f"  Processing: {audio_path.name} -> prefix '{prefix}'")
    try:
        # MFCC
        features, _ = features_from_file(str(audio_path))
        visualize_mfcc_all(features, output_dir, prefix=prefix, title=prefix)
        # Phase
        pf = phase_features_from_file(str(audio_path))
        visualize_phase_all(pf, output_dir, prefix=prefix)
        # Prosody
        pr = prosody_from_file(str(audio_path))
        visualize_prosody_all(pr, output_dir, prefix=prefix)
    except Exception as e:
        print(f"  Error processing {audio_path}: {e}")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize MFCC, phase, and prosody features for audio (heatmaps, bar charts, line plots)."
    )
    parser.add_argument(
        "input",
        help="Path to a single audio file or a directory of audio files",
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        default="viz_output",
        help="Output directory for PNG files (default: viz_output)",
    )
    args = parser.parse_args()

    paths = collect_audio_paths(args.input)
    if not paths:
        print("No audio files found.")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory: {args.output_dir}")
    print(f"Found {len(paths)} audio file(s).")

    for i, audio_path in enumerate(paths):
        print(f"[{i + 1}/{len(paths)}] {audio_path.name}")
        visualize_one_audio(audio_path, args.output_dir)

    print("Done. Visualizations saved to", args.output_dir)


if __name__ == "__main__":
    main()
