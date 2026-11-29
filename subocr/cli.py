from __future__ import annotations

import argparse
from pathlib import Path

from .core import extract_subtitles


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract hardcoded Vietnamese subtitles using PaddleOCR and VietOCR."
    )
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--output", help="Output SRT path (defaults beside the video)")
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=0.5,
        help="Seconds between analyzed frames (default: 0.5)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda:0"),
        default="cpu",
        help="Inference device for PaddleOCR and VietOCR (default: cpu)",
    )
    parser.add_argument(
        "--all-regions",
        action="store_true",
        help="Recognize text across the full frame instead of the lower 45%%",
    )
    args = parser.parse_args()

    video = Path(args.video)
    output = Path(args.output) if args.output else video.with_suffix(".srt")

    def report_progress(current: float, duration: float) -> None:
        if duration > 0:
            percent = min(100, current / duration * 100)
            print(f"\rProcessing: {percent:5.1f}% ({current:.1f}/{duration:.1f}s)", end="", flush=True)

    count = extract_subtitles(
        video_path=video,
        output_path=output,
        sample_interval=args.sample_interval,
        device=args.device,
        all_regions=args.all_regions,
        progress_callback=report_progress,
    )
    print(f"\nSaved {count} subtitle(s) to {output}")


if __name__ == "__main__":
    main()
