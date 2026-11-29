from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol


RECOGNITION_MODEL_REPO = "Vu74269/vietocr-animesub-finetune-v2"


class Detector(Protocol):
    def predict(self, image: Any) -> list[Any]: ...


class Recognizer(Protocol):
    def predict(self, image: Any) -> str: ...


@dataclass
class _Caption:
    start: float
    last_seen: float
    text: str


class _SubtitleCollector:
    def __init__(self, sample_interval: float, max_gap: float) -> None:
        self.sample_interval = sample_interval
        self.max_gap = max_gap
        self.current: _Caption | None = None
        self.captions: list[tuple[float, float, str]] = []

    def add(self, timestamp: float, text: str) -> None:
        text = text.strip()
        if not text:
            if self.current and timestamp - self.current.last_seen > self.max_gap:
                self._finish(self.current.last_seen + self.sample_interval)
            return

        if self.current and text == self.current.text and timestamp - self.current.last_seen <= self.max_gap:
            self.current.last_seen = timestamp
            return

        if self.current:
            self._finish(self.current.last_seen + self.sample_interval)
        self.current = _Caption(timestamp, timestamp, text)

    def finish(self, duration: float) -> list[tuple[float, float, str]]:
        if self.current:
            self._finish(min(duration, self.current.last_seen + self.sample_interval))
        return self.captions

    def _finish(self, end: float) -> None:
        if self.current:
            end = max(self.current.start + 0.01, end)
            self.captions.append((self.current.start, end, self.current.text))
            self.current = None


def _format_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def _format_srt(captions: list[tuple[float, float, str]]) -> str:
    blocks = []
    for index, (start, end, text) in enumerate(captions, start=1):
        blocks.append(
            f"{index}\n{_format_timestamp(start)} --> {_format_timestamp(end)}\n{text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _ssim_region(rgb_image: Any, all_regions: bool) -> Any:
    height, width = rgb_image.shape[:2]
    top = 0 if all_regions else int(height * 0.55)
    left = int(width * 0.35)
    right = max(left + 1, int(width * 0.65))
    if right - left < 8:
        left, right = 0, width
    return rgb_image[top:, left:right]


def _frames_are_similar(previous: Any, current: Any, threshold: int) -> bool:
    if threshold == 100:
        return False

    from skimage.metrics import structural_similarity

    min_dimension = min(previous.shape[0], previous.shape[1])
    window_size = min(7, min_dimension)
    if window_size % 2 == 0:
        window_size -= 1
    if window_size < 3:
        return False

    score = structural_similarity(
        previous,
        current,
        channel_axis=-1,
        data_range=255,
        win_size=window_size,
    )
    return score > threshold / 100


def _resize_detection_region(rgb_image: Any) -> Any:
    import cv2

    height, width = rgb_image.shape[:2]
    scale_ratio = 1.0
    if width > 720:
        scale_ratio = 720 / width

    min_required_ratio = 64 / min(width, height)
    if scale_ratio < min_required_ratio:
        scale_ratio = min_required_ratio

    target_width = max(2, int(width * scale_ratio) & ~1)
    target_height = max(2, int(height * scale_ratio) & ~1)
    if target_width == width and target_height == height:
        return rgb_image
    return cv2.resize(
        rgb_image,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA,
    )


def _validate_crop_zones(
    crop_zones: list[dict[str, int]] | None,
    frame_width: int,
    frame_height: int,
) -> list[dict[str, int]]:
    if not crop_zones:
        return []
    if len(crop_zones) > 2:
        raise ValueError("At most two crop zones can be selected")
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Could not determine frame dimensions for crop zones")

    required_keys = {"x", "y", "width", "height"}
    for index, zone in enumerate(crop_zones, start=1):
        if set(zone) != required_keys or any(type(value) is not int for value in zone.values()):
            raise ValueError(f"Crop zone {index} must have integer x, y, width, and height")
        x, y, width, height = (zone[key] for key in ("x", "y", "width", "height"))
        if x < 0 or y < 0 or width < 8 or height < 8:
            raise ValueError(f"Crop zone {index} must be at least 8x8 pixels and start inside the frame")
        if x + width > frame_width or y + height > frame_height:
            raise ValueError(f"Crop zone {index} extends outside the {frame_width}x{frame_height} frame")
    return crop_zones


def _ordered_quad(points: Any) -> Any:
    import numpy as np

    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) != 4:
        raise ValueError(f"Expected a four-point text polygon, got {len(points)} points")

    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = points[:, 1] - points[:, 0]
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def _crop_text_region(rgb_image: Any, polygon: Any) -> Any:
    import cv2
    import numpy as np
    from PIL import Image

    points = _ordered_quad(polygon)
    top_left, top_right, bottom_right, bottom_left = points
    width = max(
        np.linalg.norm(bottom_right - bottom_left),
        np.linalg.norm(top_right - top_left),
    )
    height = max(
        np.linalg.norm(top_right - bottom_right),
        np.linalg.norm(top_left - bottom_left),
    )
    output_width = max(2, int(math.ceil(width)))
    output_height = max(2, int(math.ceil(height)))
    target = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(points, target)
    crop = cv2.warpPerspective(rgb_image, transform, (output_width, output_height))
    return Image.fromarray(crop)


def _recognize_frame(
    rgb_image: Any,
    detector: Detector,
    recognizer: Recognizer,
    all_regions: bool,
) -> str:
    import numpy as np

    detected = detector.predict(rgb_image)
    polygons = []
    for result in detected:
        polygons.extend(result.get("dt_polys", []))

    image_height = rgb_image.shape[0]
    subtitle_polygons = []
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if points.size == 0:
            continue
        top = float(points[:, 1].min())
        bottom = float(points[:, 1].max())
        center_y = (top + bottom) / 2
        if all_regions or center_y >= image_height * 0.55:
            subtitle_polygons.append(
                (top, bottom, float(points[:, 0].min()), polygon)
            )

    subtitle_polygons.sort(key=lambda item: (item[0], item[2]))
    rows: list[dict[str, Any]] = []
    for top, bottom, left, polygon in subtitle_polygons:
        row = next(
            (
                candidate
                for candidate in rows
                if top < candidate["bottom"] and bottom > candidate["top"]
            ),
            None,
        )
        if row is None:
            rows.append({"top": top, "bottom": bottom, "boxes": [(left, polygon)]})
        else:
            row["top"] = min(row["top"], top)
            row["bottom"] = max(row["bottom"], bottom)
            row["boxes"].append((left, polygon))

    recognized_lines = []
    for row in sorted(rows, key=lambda item: item["top"]):
        recognized_boxes = []
        for _, polygon in sorted(row["boxes"], key=lambda item: item[0]):
            text = recognizer.predict(_crop_text_region(rgb_image, polygon)).strip()
            if text:
                recognized_boxes.append(text)
        if recognized_boxes:
            recognized_lines.append(" ".join(recognized_boxes))
    return "\n".join(recognized_lines)


def _load_ocr_models(device: str) -> tuple[Detector, Recognizer]:
    from huggingface_hub import hf_hub_download
    import torch
    import paddle
    from paddleocr import TextDetection
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    config_path = hf_hub_download(
        repo_id=RECOGNITION_MODEL_REPO,
        filename="config.yml",
    )
    weights_path = hf_hub_download(
        repo_id=RECOGNITION_MODEL_REPO,
        filename="transformerocr.pth",
    )

    if device == "cuda:0":
        _validate_cuda_backends(torch, paddle)

    paddle_device = "gpu:0" if device == "cuda:0" else "cpu"
    # Avoid an unsupported PIR attribute in Paddle's CPU oneDNN inference path.
    detector = TextDetection(device=paddle_device, enable_mkldnn=False)

    config = Cfg.load_config_from_file(str(config_path))
    config["weights"] = str(weights_path)
    config["device"] = device
    recognizer = Predictor(config)
    return detector, recognizer


def _validate_cuda_backends(torch_module: Any, paddle_module: Any) -> None:
    problems = []
    if not torch_module.cuda.is_available():
        if torch_module.version.cuda is None:
            problems.append("PyTorch is a CPU-only build")
        else:
            problems.append("PyTorch cannot access a CUDA device")

    if not paddle_module.device.is_compiled_with_cuda():
        problems.append("PaddlePaddle is a CPU-only build")
    elif paddle_module.device.cuda.device_count() < 1:
        problems.append("PaddlePaddle cannot detect a CUDA device")

    if problems:
        details = "; ".join(problems)
        raise RuntimeError(
            f"CUDA was requested, but {details}. Select 'cpu' in SubOCR, or "
            "install CUDA-enabled PyTorch and PaddlePaddle builds compatible "
            "with your NVIDIA driver."
        )


def extract_subtitles(
    video_path: str | Path,
    output_path: str | Path,
    frames_to_skip: int = 1,
    ssim_threshold: int = 94,
    device: str = "cpu",
    all_regions: bool = False,
    crop_zones: list[dict[str, int]] | None = None,
    progress_callback: Callable[[float, float], None] | None = None,
) -> int:
    """Extract Vietnamese hardcoded subtitles and save them in SRT format."""
    import cv2

    video_path = Path(video_path)
    output_path = Path(output_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if isinstance(frames_to_skip, bool) or not isinstance(frames_to_skip, int) or frames_to_skip < 0:
        raise ValueError("frames_to_skip must be a non-negative integer")
    if isinstance(ssim_threshold, bool) or not isinstance(ssim_threshold, int) or not 0 <= ssim_threshold <= 100:
        raise ValueError("ssim_threshold must be an integer between 0 and 100")
    if device not in {"cpu", "cuda:0"}:
        raise ValueError("device must be 'cpu' or 'cuda:0'")
    if video_path.resolve() == output_path.resolve():
        raise ValueError("The output subtitle path must not overwrite the input video")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frame_index = 0
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not determine a valid video frame rate")
        crop_zones = _validate_crop_zones(crop_zones, frame_width, frame_height)

        duration = frame_count / fps if frame_count > 0 else 0.0
        frame_step = frames_to_skip + 1
        actual_interval = frame_step / fps
        collector = _SubtitleCollector(actual_interval, max(0.75, actual_interval * 2.5))
        detector, recognizer = _load_ocr_models(device)
        previous_ssim_regions = None
        last_ocr_text = ""

        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_index % frame_step == 0:
                timestamp = frame_index / fps
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if crop_zones:
                    processing_regions = [
                        rgb_image[zone["y"]:zone["y"] + zone["height"], zone["x"]:zone["x"] + zone["width"]]
                        for zone in crop_zones
                    ]
                elif all_regions:
                    processing_regions = [rgb_image]
                else:
                    bottom_start = (rgb_image.shape[0] * 2) // 3
                    processing_regions = [rgb_image[bottom_start:, :]]
                processing_regions = [
                    _resize_detection_region(region)
                    for region in processing_regions
                ]
                is_similar = False
                if ssim_threshold < 100:
                    current_ssim_regions = [
                        _ssim_region(region, True)
                        for region in processing_regions
                    ]
                    if previous_ssim_regions is not None:
                        is_similar = all(
                            _frames_are_similar(previous, current, ssim_threshold)
                            for previous, current in zip(
                                previous_ssim_regions,
                                current_ssim_regions,
                                strict=True,
                            )
                        )
                    previous_ssim_regions = current_ssim_regions

                if is_similar:
                    text = last_ocr_text
                else:
                    recognition_regions = [
                        _recognize_frame(
                            region,
                            detector,
                            recognizer,
                            True,
                        )
                        for region in processing_regions
                    ]
                    text = "\n".join(text for text in recognition_regions if text)
                    last_ocr_text = text
                collector.add(timestamp, text)
                if progress_callback:
                    progress_callback(timestamp, duration)
            frame_index += 1
    finally:
        capture.release()

    captions = collector.finish(duration or (frame_index / fps))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_format_srt(captions), encoding="utf-8")
    return len(captions)
