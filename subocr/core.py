from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, overload


RECOGNITION_MODEL_REPO = "Vu74269/vietocr-animesub-finetune-v2"
_STITCH_MAX_WIDTH = 1500
_STITCH_MAX_HEIGHT = 1500
_STITCH_SPACING = 10
_STITCH_MAX_COLS = 3
_STITCH_MAX_ROWS = 10
# Keep the full-resolution frames retained for overlays within a bounded batch.
_ANNOTATED_FRAME_BATCH_LIMIT = 4


class Detector(Protocol):
    def predict(self, image: Any) -> list[Any]: ...


class Recognizer(Protocol):
    @overload
    def predict(self, image: Any, return_prob: Literal[False] = False) -> str: ...

    @overload
    def predict(self, image: Any, return_prob: Literal[True]) -> tuple[str, Any]: ...


@dataclass
class _Caption:
    start: float
    last_seen: float
    text: str
    observations: list[tuple[str, float]]


@dataclass
class _PendingFrameEvent:
    timestamp: float
    region_indices: list[int] | None
    frame_index: int | None = None
    source_frame: Any | None = None
    region_bounds: list[tuple[int, int, int, int]] | None = None


class _SubtitleCollector:
    def __init__(
        self,
        sample_interval: float,
        max_gap: float,
        similarity_threshold: int = 80,
    ) -> None:
        self.sample_interval = sample_interval
        self.max_gap = max_gap
        self.similarity_threshold = similarity_threshold
        self.current: _Caption | None = None
        self.captions: list[tuple[float, float, str]] = []

    def add(
        self,
        timestamp: float,
        text: str,
        confidence: float = 0.0,
        visually_continuous: bool = False,
    ) -> None:
        text = text.strip()
        if not text:
            gap = (
                timestamp
                - self.current.last_seen
                - self.sample_interval
                if self.current
                else 0.0
            )
            if self.current and gap > self.max_gap:
                self._finish(self.current.last_seen + self.sample_interval)
            return

        gap = (
            timestamp - self.current.last_seen - self.sample_interval
            if self.current
            else 0.0
        )
        if (
            self.current
            and (gap <= self.max_gap or visually_continuous)
            and _levenshtein_similarity(
                self.current.text,
                text,
                self.similarity_threshold,
            )
            >= self.similarity_threshold
        ):
            self.current.last_seen = timestamp
            self.current.observations.append((text, confidence))
            return

        if self.current:
            self._finish(self.current.last_seen + self.sample_interval)
        self.current = _Caption(
            timestamp,
            timestamp,
            text,
            [(text, confidence)],
        )

    def finish(self, duration: float) -> list[tuple[float, float, str]]:
        if self.current:
            self._finish(min(duration, self.current.last_seen + self.sample_interval))
        return self.captions

    def _finish(self, end: float) -> None:
        if self.current:
            end = max(self.current.start + 0.01, end)
            counts = Counter(text for text, _ in self.current.observations)
            most_common_count = max(counts.values())
            candidates = [
                text for text, count in counts.items() if count == most_common_count
            ]
            if len(candidates) == 1:
                text = candidates[0]
            else:
                confidence_by_text: dict[str, list[float]] = {}
                for observed_text, confidence in self.current.observations:
                    confidence_by_text.setdefault(observed_text, []).append(confidence)
                text = max(
                    candidates,
                    key=lambda candidate: sum(confidence_by_text[candidate])
                    / len(confidence_by_text[candidate]),
                )
            self.captions.append((self.current.start, end, text))
            self.current = None


def _levenshtein_similarity(first: str, second: str, threshold: int = 0) -> int:
    first = first.replace(" ", "")
    second = second.replace(" ", "")
    if first == second:
        return 100

    first_length = len(first)
    second_length = len(second)
    if first_length == 0 or second_length == 0:
        return 0

    total_length = first_length + second_length
    best_possible_distance = abs(first_length - second_length)
    best_possible_score = (
        (total_length - best_possible_distance) / total_length
    ) * 100
    if threshold > 0 and best_possible_score < threshold:
        return 0

    if second_length > first_length:
        first, second = second, first
        first_length, second_length = second_length, first_length

    previous_row = list(range(second_length + 1))
    current_row = [0] * (second_length + 1)
    for first_index in range(first_length):
        current_row[0] = first_index + 1
        for second_index in range(second_length):
            substitution_cost = 0 if first[first_index] == second[second_index] else 2
            current_row[second_index + 1] = min(
                previous_row[second_index + 1] + 1,
                current_row[second_index] + 1,
                previous_row[second_index] + substitution_cost,
            )
        previous_row, current_row = current_row, previous_row

    distance = previous_row[second_length]
    return round(((total_length - distance) / total_length) * 100)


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


def _apply_brightness_threshold(rgb_image: Any, threshold: int) -> Any:
    import cv2

    gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray_image, threshold, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(rgb_image, rgb_image, mask=mask)


def _stitch_columns(width: int) -> int:
    return min(
        _STITCH_MAX_COLS,
        max(1, (_STITCH_MAX_WIDTH + _STITCH_SPACING) // (width + _STITCH_SPACING)),
    )


def _detection_batch_limit(width: int, height: int) -> int:
    columns = _stitch_columns(width)
    rows = min(
        _STITCH_MAX_ROWS,
        max(1, (_STITCH_MAX_HEIGHT + _STITCH_SPACING) // (height + _STITCH_SPACING)),
    )
    return columns * rows


def _stitch_detection_regions(
    regions: list[Any],
) -> tuple[Any, list[tuple[int, int, int, int]]]:
    import numpy as np

    if not regions:
        raise ValueError("Cannot stitch an empty detection batch")

    height, width = regions[0].shape[:2]
    if any(region.shape[:2] != (height, width) for region in regions):
        raise ValueError("All images in a detection batch must have the same size")

    columns = _stitch_columns(width)
    actual_columns = min(len(regions), columns)
    rows = (len(regions) + columns - 1) // columns
    canvas_width = actual_columns * width + (actual_columns - 1) * _STITCH_SPACING
    canvas_height = rows * height + (rows - 1) * _STITCH_SPACING
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=regions[0].dtype)

    mappings = []
    for index, region in enumerate(regions):
        row = index // columns
        column = index % columns
        x = column * (width + _STITCH_SPACING)
        y = row * (height + _STITCH_SPACING)
        canvas[y:y + height, x:x + width] = region
        mappings.append((x, y, width, height))

    return canvas, mappings


def _unstitch_detection_polygons(
    detections: list[Any],
    mappings: list[tuple[int, int, int, int]],
) -> list[list[Any]]:
    import numpy as np

    if len(detections) != 1:
        raise RuntimeError(
            "PaddleOCR returned "
            f"{len(detections)} results for one stitched image"
        )

    polygons_by_region: list[list[Any]] = [[] for _ in mappings]
    for polygon in detections[0].get("dt_polys", []):
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if points.size == 0:
            continue

        polygon_left = float(points[:, 0].min())
        polygon_right = float(points[:, 0].max())
        polygon_top = float(points[:, 1].min())
        polygon_bottom = float(points[:, 1].max())
        for index, (x, y, width, height) in enumerate(mappings):
            left = max(polygon_left, x)
            right = min(polygon_right, x + width)
            top = max(polygon_top, y)
            bottom = min(polygon_bottom, y + height)
            if right - left < 5 or bottom - top < 5:
                continue

            local_points = points.copy()
            local_points[:, 0] = np.clip(local_points[:, 0] - x, 0, width - 1)
            local_points[:, 1] = np.clip(local_points[:, 1] - y, 0, height - 1)
            polygons_by_region[index].append(local_points.tolist())

    return polygons_by_region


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


def _save_detection_overlay(
    frame: Any,
    frame_index: int,
    run_id: int,
    output_dir: Path,
    regions: list[Any],
    region_bounds: list[tuple[int, int, int, int]],
    polygons_by_region: list[list[Any]],
) -> Path | None:
    import cv2
    import numpy as np

    if not any(polygons_by_region):
        return None

    annotated_frame = frame.copy()
    for region, bounds, polygons in zip(
        regions,
        region_bounds,
        polygons_by_region,
        strict=True,
    ):
        origin_x, origin_y, original_width, original_height = bounds
        region_height, region_width = region.shape[:2]
        scale_x = original_width / region_width
        scale_y = original_height / region_height
        for polygon in polygons:
            points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
            points[:, 0] = origin_x + points[:, 0] * scale_x
            points[:, 1] = origin_y + points[:, 1] * scale_y
            points[:, 0] = np.clip(np.rint(points[:, 0]), 0, frame.shape[1] - 1)
            points[:, 1] = np.clip(np.rint(points[:, 1]), 0, frame.shape[0] - 1)
            cv2.polylines(
                annotated_frame,
                [points.astype(np.int32)],
                isClosed=True,
                color=(0, 255, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

    success, encoded = cv2.imencode(
        ".jpg",
        annotated_frame,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )
    if not success:
        raise OSError("Could not encode a frame with detected bounding boxes")

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"frame_{frame_index:08d}_{run_id}.jpg"
    try:
        with path.open("xb") as output_file:
            output_file.write(encoded.tobytes())
    except FileExistsError as error:
        raise FileExistsError(f"Detection frame already exists: {path}") from error
    return path


def _recognize_detected_frame(
    rgb_image: Any,
    detected: list[Any],
    recognizer: Recognizer,
    all_regions: bool,
    confidence_threshold: int | None = None,
) -> tuple[str, float]:
    import numpy as np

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
    box_confidences = []
    for row in sorted(rows, key=lambda item: item["top"]):
        recognized_boxes = []
        for _, polygon in sorted(row["boxes"], key=lambda item: item[0]):
            crop = _crop_text_region(rgb_image, polygon)
            prediction = recognizer.predict(crop, return_prob=True)
            if isinstance(prediction, tuple) and len(prediction) == 2:
                text, confidence = prediction
            elif isinstance(prediction, str) and (
                confidence_threshold is None or confidence_threshold == 0
            ):
                text = prediction
                confidence = None
            else:
                if confidence_threshold not in (None, 0):
                    raise RuntimeError(
                        "VietOCR did not return a confidence score for this text box"
                    )
                raise RuntimeError("VietOCR returned an invalid recognition result")

            text = text.strip()
            if not text:
                continue
            if confidence is None:
                if confidence_threshold not in (None, 0):
                    raise RuntimeError(
                        "VietOCR confidence filtering is unavailable with the "
                        "current decoder; disable the confidence threshold"
                    )
                confidence_score = 0.0
            else:
                confidence_score = float(confidence)
                if not math.isfinite(confidence_score) or not 0 <= confidence_score <= 1:
                    raise RuntimeError(
                        f"VietOCR returned an invalid confidence score: {confidence_score}"
                    )
            if (
                confidence_threshold not in (None, 0)
                and confidence_score * 100 < confidence_threshold
            ):
                continue
            if text:
                recognized_boxes.append(text)
                box_confidences.append(confidence_score)
        if recognized_boxes:
            recognized_lines.append(" ".join(recognized_boxes))
    frame_confidence = (
        sum(box_confidences) / len(box_confidences)
        if box_confidences
        else 0.0
    )
    return "\n".join(recognized_lines), frame_confidence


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
            f"CUDA was requested, but {details}. Select 'cpu' in VietSubOCR, or "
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
    save_detection_frames_dir: str | Path | None = None,
    brightness_threshold: int | None = 100,
    confidence_threshold: int | None = 75,
    text_similarity_threshold: int = 80,
    max_merge_gap_sec: float = 0.1,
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
    if brightness_threshold is not None and (
        isinstance(brightness_threshold, bool)
        or not isinstance(brightness_threshold, int)
        or not 0 <= brightness_threshold <= 255
    ):
        raise ValueError("brightness_threshold must be an integer between 0 and 255")
    if confidence_threshold is not None and (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, int)
        or not 0 <= confidence_threshold <= 100
    ):
        raise ValueError("confidence_threshold must be an integer between 0 and 100")
    if (
        isinstance(text_similarity_threshold, bool)
        or not isinstance(text_similarity_threshold, int)
        or not 0 <= text_similarity_threshold <= 100
    ):
        raise ValueError("text_similarity_threshold must be an integer between 0 and 100")
    if (
        isinstance(max_merge_gap_sec, bool)
        or not isinstance(max_merge_gap_sec, (int, float))
        or not math.isfinite(max_merge_gap_sec)
        or max_merge_gap_sec < 0
    ):
        raise ValueError("max_merge_gap_sec must be a non-negative finite number")
    if device not in {"cpu", "cuda:0"}:
        raise ValueError("device must be 'cpu' or 'cuda:0'")
    if video_path.resolve() == output_path.resolve():
        raise ValueError("The output subtitle path must not overwrite the input video")
    detection_output_dir = (
        Path(save_detection_frames_dir)
        if save_detection_frames_dir is not None
        else None
    )
    detection_run_id = time.time_ns() if detection_output_dir is not None else None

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
        collector = _SubtitleCollector(
            actual_interval,
            max_merge_gap_sec,
            text_similarity_threshold,
        )
        detector, recognizer = _load_ocr_models(device)
        previous_ssim_regions = None
        last_ocr_text = ""
        last_ocr_confidence = 0.0
        region_count = len(crop_zones) or 1
        pending_regions = [[] for _ in range(region_count)]
        pending_events: list[_PendingFrameEvent] = []
        pending_frame_count = 0
        pending_frame_limit: int | None = None

        def flush_detection_batch() -> None:
            nonlocal last_ocr_text, last_ocr_confidence
            nonlocal pending_frame_count, pending_frame_limit
            if not pending_frame_count:
                return

            polygons_by_zone = []
            for regions in pending_regions:
                mosaic, mappings = _stitch_detection_regions(regions)
                detections = detector.predict(mosaic)
                polygons_by_zone.append(
                    _unstitch_detection_polygons(detections, mappings)
                )

            if detection_output_dir is not None and detection_run_id is not None:
                for event in pending_events:
                    if (
                        event.region_indices is None
                        or event.source_frame is None
                        or event.frame_index is None
                        or event.region_bounds is None
                    ):
                        continue
                    event_regions = [
                        pending_regions[region_index][batch_index]
                        for region_index, batch_index in enumerate(event.region_indices)
                    ]
                    event_polygons = [
                        polygons_by_zone[region_index][batch_index]
                        for region_index, batch_index in enumerate(event.region_indices)
                    ]
                    _save_detection_overlay(
                        event.source_frame,
                        event.frame_index,
                        detection_run_id,
                        detection_output_dir,
                        event_regions,
                        event.region_bounds,
                        event_polygons,
                    )

            recognized_by_region = []
            for regions, polygons_by_region in zip(
                pending_regions,
                polygons_by_zone,
                strict=True,
            ):
                recognized_by_region.append(
                    [
                        _recognize_detected_frame(
                            region,
                            [{"dt_polys": polygons}],
                            recognizer,
                            True,
                            confidence_threshold,
                        )
                        for region, polygons in zip(
                            regions,
                            polygons_by_region,
                            strict=True,
                        )
                    ]
                )

            for event in pending_events:
                visually_continuous = event.region_indices is None
                if event.region_indices is None:
                    text = last_ocr_text
                    confidence = last_ocr_confidence
                else:
                    region_results = [
                        recognized_by_region[region_index][batch_index]
                        for region_index, batch_index in enumerate(event.region_indices)
                    ]
                    text = "\n".join(
                        region_text
                        for region_text, _ in region_results
                        if region_text
                    )
                    confidences = [
                        region_confidence
                        for region_text, region_confidence in region_results
                        if region_text
                    ]
                    confidence = (
                        sum(confidences) / len(confidences)
                        if confidences
                        else 0.0
                    )
                    last_ocr_text = text
                    last_ocr_confidence = confidence
                collector.add(
                    event.timestamp,
                    text,
                    confidence,
                    visually_continuous=visually_continuous,
                )

            for regions in pending_regions:
                regions.clear()
            pending_events.clear()
            pending_frame_count = 0
            pending_frame_limit = None

        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_index % frame_step == 0:
                timestamp = frame_index / fps
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if crop_zones:
                    region_bounds = [
                        (zone["x"], zone["y"], zone["width"], zone["height"])
                        for zone in crop_zones
                    ]
                    processing_regions = [
                        rgb_image[zone["y"]:zone["y"] + zone["height"], zone["x"]:zone["x"] + zone["width"]]
                        for zone in crop_zones
                    ]
                elif all_regions:
                    height, width = rgb_image.shape[:2]
                    region_bounds = [(0, 0, width, height)]
                    processing_regions = [rgb_image]
                else:
                    height, width = rgb_image.shape[:2]
                    bottom_start = (height * 2) // 3
                    region_bounds = [(0, bottom_start, width, height - bottom_start)]
                    processing_regions = [rgb_image[bottom_start:, :]]
                processing_regions = [
                    _resize_detection_region(region)
                    for region in processing_regions
                ]
                if brightness_threshold is not None:
                    processing_regions = [
                        _apply_brightness_threshold(region, brightness_threshold)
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
                    if pending_frame_count:
                        if pending_events[-1].region_indices is None:
                            pending_events[-1].timestamp = timestamp
                        else:
                            pending_events.append(_PendingFrameEvent(timestamp, None))
                    else:
                        collector.add(
                            timestamp,
                            last_ocr_text,
                            last_ocr_confidence,
                            visually_continuous=True,
                        )
                else:
                    if pending_frame_count and any(
                        pending_regions[index]
                        and pending_regions[index][0].shape != region.shape
                        for index, region in enumerate(processing_regions)
                    ):
                        flush_detection_batch()
                    if not pending_frame_count:
                        pending_frame_limit = min(
                            _detection_batch_limit(region.shape[1], region.shape[0])
                            for region in processing_regions
                        )
                        if detection_output_dir is not None:
                            pending_frame_limit = min(
                                pending_frame_limit,
                                _ANNOTATED_FRAME_BATCH_LIMIT,
                            )
                    region_indices = []
                    for region_index, region in enumerate(processing_regions):
                        region_indices.append(len(pending_regions[region_index]))
                        pending_regions[region_index].append(region)
                    pending_events.append(
                        _PendingFrameEvent(
                            timestamp,
                            region_indices,
                            frame_index=frame_index,
                            source_frame=(
                                frame.copy()
                                if detection_output_dir is not None
                                else None
                            ),
                            region_bounds=region_bounds,
                        )
                    )
                    pending_frame_count += 1
                    if pending_frame_limit is None:
                        raise RuntimeError("Detection batch limit was not initialized")
                    if pending_frame_count >= pending_frame_limit:
                        flush_detection_batch()

                if progress_callback:
                    progress_callback(timestamp, duration)
            frame_index += 1
        flush_detection_batch()
    finally:
        capture.release()

    captions = collector.finish(duration or (frame_index / fps))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_format_srt(captions), encoding="utf-8")
    return len(captions)
