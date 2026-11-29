from __future__ import annotations

import argparse
from pathlib import Path

from .core import extract_subtitles


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _percentage(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer from 0 to 100") from error
    if not 0 <= parsed <= 100:
        raise argparse.ArgumentTypeError("must be between 0 and 100")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract hardcoded Vietnamese subtitles using PaddleOCR and VietOCR."
    )
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--output", help="Output SRT path (defaults beside the video)")
    parser.add_argument(
        "--frames-to-skip",
        "--frames_to_skip",
        dest="frames_to_skip",
        type=_nonnegative_int,
        default=1,
        help="Frames to skip between OCR samples (default: 1)",
    )
    parser.add_argument(
        "--ssim-threshold",
        "--ssim_threshold",
        dest="ssim_threshold",
        type=_percentage,
        default=94,
        help="Skip OCR when SSIM is above this percentage (default: 94; 100 disables SSIM filtering)",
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
        frames_to_skip=args.frames_to_skip,
        ssim_threshold=args.ssim_threshold,
        device=args.device,
        all_regions=args.all_regions,
        progress_callback=report_progress,
    )
    print(f"\nSaved {count} subtitle(s) to {output}")


if __name__ == "__main__":
    main()
