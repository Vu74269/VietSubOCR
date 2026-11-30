from __future__ import annotations

import argparse
import math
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


def _brightness_threshold(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer from 0 to 255") from error
    if not 0 <= parsed <= 255:
        raise argparse.ArgumentTypeError("must be between 0 and 255")
    return parsed


def _nonnegative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite number zero or greater")
    return parsed


def _crop_zone(value: str) -> dict[str, int]:
    try:
        x, y, width, height = (int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must use X,Y,WIDTH,HEIGHT with integer pixel values"
        ) from error
    if x < 0 or y < 0 or width < 8 or height < 8:
        raise argparse.ArgumentTypeError(
            "X and Y must be non-negative and width and height at least 8"
        )
    return {"x": x, "y": y, "width": width, "height": height}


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
        "--brightness-threshold",
        type=_brightness_threshold,
        default=100,
        help="Mask pixels with grayscale brightness at or below this value before OCR (default: 100; use 0 to disable)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=_percentage,
        default=75,
        help="Discard VietOCR text-box results with confidence below this percentage (default: 75; use 0 to disable)",
    )
    parser.add_argument(
        "--text-similarity-threshold",
        type=_percentage,
        default=80,
        help="Minimum text similarity percentage for merging frame results (default: 80)",
    )
    parser.add_argument(
        "--max-merge-gap",
        type=_nonnegative_float,
        default=0.1,
        help="Maximum gap in seconds for merging similar subtitle results (default: 0.1)",
    )
    parser.add_argument(
        "--crop-zone",
        action="append",
        type=_crop_zone,
        metavar="X,Y,WIDTH,HEIGHT",
        help="Crop zone in source-frame pixels; repeat once for a second zone (maximum two)",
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
        help="Recognize text across the full frame instead of cropping to the bottom third",
    )
    parser.add_argument(
        "--save-detections",
        action="store_true",
        help="Save full-size frames with detected boxes beside the SRT output",
    )
    args = parser.parse_args()
    if args.crop_zone and len(args.crop_zone) > 2:
        parser.error("--crop-zone can be specified at most twice")

    video = Path(args.video)
    output = Path(args.output) if args.output else video.with_suffix(".srt")
    detection_frames_dir = (
        output.parent / f"{output.stem}_detections"
        if args.save_detections
        else None
    )

    def report_progress(current: float, duration: float) -> None:
        if duration > 0:
            percent = min(100, current / duration * 100)
            print(f"\rProcessing: {percent:5.1f}% ({current:.1f}/{duration:.1f}s)", end="", flush=True)

    count = extract_subtitles(
        video_path=video,
        output_path=output,
        frames_to_skip=args.frames_to_skip,
        ssim_threshold=args.ssim_threshold,
        brightness_threshold=args.brightness_threshold,
        confidence_threshold=args.confidence_threshold,
        text_similarity_threshold=args.text_similarity_threshold,
        max_merge_gap_sec=args.max_merge_gap,
        crop_zones=args.crop_zone,
        device=args.device,
        all_regions=args.all_regions,
        progress_callback=report_progress,
        save_detection_frames_dir=detection_frames_dir,
    )
    print(f"\nSaved {count} subtitle(s) to {output}")
    if detection_frames_dir is not None:
        print(f"Frames with detected boxes (if any) saved to {detection_frames_dir}")


if __name__ == "__main__":
    main()
