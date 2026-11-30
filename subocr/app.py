from __future__ import annotations

import math
import ntpath
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from PIL import Image, ImageTk

from .core import extract_subtitles


@dataclass
class _Progress:
    current: float
    total: float


@dataclass
class _Finished:
    count: int
    output: Path
    detection_frames_dir: Path | None = None


@dataclass
class _Failed:
    error: Exception


_AppMessage = _Progress | _Finished | _Failed


def _match_path_separators(path: str, reference_path: str) -> str:
    if "\\" in reference_path and "/" not in reference_path:
        return path.replace("/", "\\")
    if "/" in reference_path and "\\" not in reference_path:
        return path.replace("\\", "/")
    return path


def _srt_output_path(video_path: str, output_directory: str) -> Path:
    video = Path(video_path)
    directory = Path(output_directory) if output_directory else video.parent
    return directory / video.with_suffix(".srt").name


class CropRegionSelector:
    def __init__(
        self,
        root: tk.Tk,
        rgb_image: Any,
        capture: Any,
        frame_count: int,
        fps: float,
        crop_zones: list[dict[str, int]],
        on_save: Callable[[list[dict[str, int]]], None],
    ) -> None:
        self.rgb_image = rgb_image
        self.image_height, self.image_width = rgb_image.shape[:2]
        self.capture = capture
        self.frame_count = max(1, frame_count)
        self.fps = fps if math.isfinite(fps) and fps > 0 else None
        self.current_frame_index = 0
        self.zones = [zone.copy() for zone in crop_zones]
        self.on_save = on_save
        scale = min(960 / self.image_width, 540 / self.image_height, 1.0)
        self.display_width = max(1, round(self.image_width * scale))
        self.display_height = max(1, round(self.image_height * scale))
        self.scale_x = self.image_width / self.display_width
        self.scale_y = self.image_height / self.display_height
        self.preview = Image.fromarray(rgb_image).resize(
            (self.display_width, self.display_height),
            Image.Resampling.LANCZOS,
        )
        self.photo = ImageTk.PhotoImage(self.preview)
        self.selected_zone: int | None = None
        self.drag_mode: str | None = None
        self.drag_start: tuple[int, int] | None = None
        self.drag_item: int | None = None
        self.drag_zone_index: int | None = None
        self.drag_origin_zone: dict[str, int] | None = None

        self.window = tk.Toplevel(root)
        self.window.title("Select crop regions")
        self.window.transient(root)
        self.window.protocol("WM_DELETE_WINDOW", self._close)
        ttk.Label(
            self.window,
            text=(
                "Drag outside a region to add one. Drag inside to move it; "
                "drag its bottom-right handle to resize."
            ),
            padding=(10, 8),
        ).pack(anchor="w")
        self.canvas = tk.Canvas(
            self.window,
            width=self.display_width,
            height=self.display_height,
            cursor="crosshair",
            highlightthickness=0,
        )
        self.canvas.pack(padx=10)
        self.canvas.bind("<ButtonPress-1>", self._start_selection)
        self.canvas.bind("<B1-Motion>", self._update_selection)
        self.canvas.bind("<ButtonRelease-1>", self._finish_selection)
        self.canvas.bind("<Delete>", self._remove_selected_event)
        self.canvas.bind("<BackSpace>", self._remove_selected_event)

        navigation = ttk.Frame(self.window, padding=(10, 4))
        navigation.pack(fill=tk.X)
        self.previous_frame_button = ttk.Button(
            navigation,
            text="Previous frame",
            command=self._previous_frame,
        )
        self.previous_frame_button.pack(side=tk.LEFT, padx=(0, 6))
        self.frame_scale = ttk.Scale(
            navigation,
            from_=0,
            to=self.frame_count - 1,
            command=self._on_frame_scale,
            state=tk.NORMAL if self.frame_count > 1 else tk.DISABLED,
        )
        self.frame_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.next_frame_button = ttk.Button(
            navigation,
            text="Next frame",
            command=self._next_frame,
        )
        self.next_frame_button.pack(side=tk.LEFT, padx=(6, 0))
        self.frame_status = tk.StringVar()
        ttk.Label(navigation, textvariable=self.frame_status, width=28).pack(
            side=tk.LEFT,
            padx=(8, 0),
        )

        controls = ttk.Frame(self.window, padding=10)
        controls.pack(fill=tk.X)
        self.status = tk.StringVar()
        ttk.Label(controls, textvariable=self.status).pack(side=tk.LEFT, expand=True, anchor="w")
        self.remove_button = ttk.Button(
            controls,
            text="Remove selected",
            command=self._remove_selected,
            state=tk.DISABLED,
        )
        self.remove_button.pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Clear all", command=self._clear).pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Cancel", command=self._close).pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Use zones", command=self._save).pack(side=tk.LEFT, padx=4)
        ttk.Label(
            self.window,
            text="No regions selected uses the default bottom-third crop.",
            padding=(10, 0, 10, 8),
        ).pack(anchor="w")
        self._update_frame_controls()
        self._redraw()
        self.window.grab_set()

    def _frame_description(self) -> str:
        description = f"Frame {self.current_frame_index + 1} / {self.frame_count}"
        if self.fps is not None:
            description += f" ({self.current_frame_index / self.fps:.2f}s)"
        return description

    def _update_frame_controls(self) -> None:
        self.frame_status.set(self._frame_description())
        self.previous_frame_button.configure(
            state=(
                tk.NORMAL
                if self.frame_count > 1 and self.current_frame_index > 0
                else tk.DISABLED
            )
        )
        self.next_frame_button.configure(
            state=(
                tk.NORMAL
                if self.frame_count > 1
                and self.current_frame_index < self.frame_count - 1
                else tk.DISABLED
            )
        )
        self.frame_scale.set(self.current_frame_index)

    def _on_frame_scale(self, value: str) -> None:
        self._show_frame(round(float(value)))

    def _previous_frame(self) -> None:
        self._show_frame(self.current_frame_index - 1)

    def _next_frame(self) -> None:
        self._show_frame(self.current_frame_index + 1)

    def _show_frame(self, frame_index: int) -> None:
        import cv2

        frame_index = min(max(frame_index, 0), self.frame_count - 1)
        if frame_index == self.current_frame_index:
            return

        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = self.capture.read()
        if not success:
            self.frame_status.set(f"Could not load frame {frame_index + 1}.")
            self.frame_scale.set(self.current_frame_index)
            return

        if frame.shape[:2] != (self.image_height, self.image_width):
            self.frame_status.set(
                f"Frame {frame_index + 1} has different dimensions."
            )
            self.frame_scale.set(self.current_frame_index)
            return

        self.rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.current_frame_index = frame_index
        self.preview = Image.fromarray(self.rgb_image).resize(
            (self.display_width, self.display_height),
            Image.Resampling.LANCZOS,
        )
        self.photo = ImageTk.PhotoImage(self.preview)
        self._reset_drag()
        self._redraw()
        self._update_frame_controls()

    def _close(self) -> None:
        self.capture.release()
        self.window.destroy()

    def _clamped_point(self, event: tk.Event) -> tuple[int, int]:
        x = min(max(event.x, 0), self.display_width - 1)
        y = min(max(event.y, 0), self.display_height - 1)
        return x, y

    def _source_point(self, point: tuple[int, int]) -> tuple[int, int]:
        return round(point[0] * self.scale_x), round(point[1] * self.scale_y)

    def _hit_test(self, point: tuple[int, int]) -> tuple[int, str] | None:
        x, y = point
        for index in reversed(range(len(self.zones))):
            zone = self.zones[index]
            left = zone["x"] / self.scale_x
            top = zone["y"] / self.scale_y
            right = (zone["x"] + zone["width"]) / self.scale_x
            bottom = (zone["y"] + zone["height"]) / self.scale_y
            if abs(x - right) <= 8 and abs(y - bottom) <= 8:
                return index, "resize"
            if left <= x <= right and top <= y <= bottom:
                return index, "move"
        return None

    def _start_selection(self, event: tk.Event) -> None:
        self.canvas.focus_set()
        point = self._clamped_point(event)
        hit = self._hit_test(point)
        self.drag_start = point
        if hit is not None:
            self.drag_zone_index, self.drag_mode = hit
            self.selected_zone = self.drag_zone_index
            self.drag_origin_zone = self.zones[self.drag_zone_index].copy()
            self._redraw()
            return

        if len(self.zones) >= 2:
            self.drag_start = None
            self.status.set("Maximum two regions. Remove one before adding another.")
            return

        self.selected_zone = None
        self.drag_mode = "draw"
        self.drag_origin_zone = None
        self._redraw()
        self.drag_item = self.canvas.create_rectangle(
            *point,
            *point,
            outline="#00ff00",
            width=2,
        )

    def _update_selection(self, event: tk.Event) -> None:
        if self.drag_start is None or self.drag_mode is None:
            return

        point = self._clamped_point(event)
        if self.drag_mode == "draw":
            if self.drag_item is not None:
                self.canvas.coords(self.drag_item, *self.drag_start, *point)
            return

        if self.drag_zone_index is None or self.drag_origin_zone is None:
            return

        source_x, source_y = self._source_point(point)
        start_x, start_y = self._source_point(self.drag_start)
        original = self.drag_origin_zone
        if self.drag_mode == "move":
            width = original["width"]
            height = original["height"]
            x = min(
                max(original["x"] + source_x - start_x, 0),
                self.image_width - width,
            )
            y = min(
                max(original["y"] + source_y - start_y, 0),
                self.image_height - height,
            )
            self.zones[self.drag_zone_index] = {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
            }
        elif self.drag_mode == "resize":
            right = min(
                max(original["x"] + 8, original["x"] + source_x - start_x + original["width"]),
                self.image_width,
            )
            bottom = min(
                max(original["y"] + 8, original["y"] + source_y - start_y + original["height"]),
                self.image_height,
            )
            self.zones[self.drag_zone_index] = {
                "x": original["x"],
                "y": original["y"],
                "width": right - original["x"],
                "height": bottom - original["y"],
            }
        self._redraw()

    def _finish_selection(self, event: tk.Event) -> None:
        if self.drag_start is None or self.drag_mode is None:
            return
        if self.drag_mode != "draw":
            self._update_selection(event)
            self._reset_drag()
            self._redraw()
            return

        x0, y0 = self.drag_start
        x1, y1 = self._clamped_point(event)
        self._reset_drag()

        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        x = max(0, round(left * self.scale_x))
        y = max(0, round(top * self.scale_y))
        right_px = min(self.image_width, round((right + 1) * self.scale_x))
        bottom_px = min(self.image_height, round((bottom + 1) * self.scale_y))
        width = right_px - x
        height = bottom_px - y
        if width < 8 or height < 8:
            self._redraw()
            self.status.set("Region must be at least 8x8 pixels.")
            return

        self.zones.append({"x": x, "y": y, "width": width, "height": height})
        self.selected_zone = len(self.zones) - 1
        self._redraw()

    def _reset_drag(self) -> None:
        self.drag_mode = None
        self.drag_start = None
        self.drag_item = None
        self.drag_zone_index = None
        self.drag_origin_zone = None

    def _redraw(self) -> None:
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        colors = ("#00ff00", "#00bfff")
        for index, zone in enumerate(self.zones):
            x0 = zone["x"] / self.scale_x
            y0 = zone["y"] / self.scale_y
            x1 = (zone["x"] + zone["width"]) / self.scale_x
            y1 = (zone["y"] + zone["height"]) / self.scale_y
            color = "#ffff00" if index == self.selected_zone else colors[index]
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2)
            self.canvas.create_text(
                x0 + 5,
                y0 + 5,
                text=str(index + 1),
                fill=color,
                anchor="nw",
            )
            if index == self.selected_zone:
                self.canvas.create_rectangle(
                    x1 - 5,
                    y1 - 5,
                    x1 + 5,
                    y1 + 5,
                    fill=color,
                    outline=color,
                )
        self.remove_button.configure(
            state=tk.NORMAL if self.selected_zone is not None else tk.DISABLED
        )
        if self.selected_zone is None:
            self.status.set(f"{len(self.zones)} of 2 regions selected")
        else:
            zone = self.zones[self.selected_zone]
            self.status.set(
                f"Region {self.selected_zone + 1}: "
                f"x={zone['x']}, y={zone['y']}, "
                f"w={zone['width']}, h={zone['height']}"
            )

    def _clear(self) -> None:
        self.zones.clear()
        self.selected_zone = None
        self._reset_drag()
        self._redraw()

    def _remove_selected(self) -> None:
        if self.selected_zone is None:
            return
        self.zones.pop(self.selected_zone)
        self.selected_zone = None
        self._redraw()

    def _remove_selected_event(self, event: tk.Event) -> str:
        if event.keysym in {"Delete", "BackSpace"}:
            self._remove_selected()
        return "break"

    def _save(self) -> None:
        self.on_save([zone.copy() for zone in self.zones])
        self._close()


class SubOCRApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("VietSubOCR - Vietnamese subtitle extractor")
        self.root.geometry("700x590")
        self.messages: queue.Queue[_AppMessage] = queue.Queue()
        self.video_path = tk.StringVar()
        self.output_directory = tk.StringVar()
        self.frames_to_skip = tk.StringVar(value="1")
        self.ssim_threshold = tk.StringVar(value="94")
        self.brightness_threshold = tk.StringVar(value="100")
        self.confidence_threshold = tk.StringVar(value="75")
        self.text_similarity_threshold = tk.StringVar(value="80")
        self.max_merge_gap = tk.StringVar(value="0.1")
        self.device = tk.StringVar(value="cpu")
        self.all_regions = tk.BooleanVar(value=False)
        self.save_detection_frames = tk.BooleanVar(value=False)
        self.crop_zones: list[dict[str, int]] = []
        self.crop_status = tk.StringVar(value="Default: bottom third")
        self.elapsed_status = tk.StringVar(value="Elapsed: 00:00:00")
        self._started_at: float | None = None
        self._configure_styles()
        self._build_ui()
        self.root.after(100, self._poll_messages)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        background = "#F3F6FB"
        foreground = "#172033"
        muted = "#64748B"
        accent = "#2563EB"
        self.root.configure(background=background)

        style.configure(".", font=("Segoe UI", 10), foreground=foreground)
        style.configure("App.TFrame", background=background)
        style.configure(
            "Card.TLabelframe",
            background="#FFFFFF",
            bordercolor="#E2E8F0",
            borderwidth=1,
            relief="solid",
        )
        style.configure(
            "Card.TLabelframe.Label",
            background="#FFFFFF",
            foreground=foreground,
            font=("Segoe UI", 10, "bold"),
        )
        style.configure("TLabel", background="#FFFFFF", foreground="#334155")
        style.configure(
            "Muted.TLabel",
            background=background,
            foreground=muted,
        )
        style.configure(
            "CardMuted.TLabel",
            background="#FFFFFF",
            foreground=muted,
        )
        style.configure(
            "Title.TLabel",
            background=background,
            foreground=foreground,
            font=("Segoe UI", 20, "bold"),
        )
        style.configure(
            "Subtitle.TLabel",
            background=background,
            foreground=muted,
            font=("Segoe UI", 10),
        )
        style.configure(
            "TEntry",
            padding=(9, 5),
            fieldbackground="#FFFFFF",
            foreground=foreground,
            bordercolor="#CBD5E1",
            lightcolor="#CBD5E1",
            darkcolor="#CBD5E1",
        )
        style.configure(
            "TCombobox",
            padding=(9, 5),
            fieldbackground="#FFFFFF",
            foreground=foreground,
            bordercolor="#CBD5E1",
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#FFFFFF")],
            foreground=[("readonly", foreground)],
        )
        style.configure(
            "TButton",
            padding=(12, 6),
            background="#E2E8F0",
            foreground="#1E293B",
            borderwidth=0,
        )
        style.map("TButton", background=[("active", "#CBD5E1")])
        style.configure(
            "Primary.TButton",
            padding=(18, 8),
            background=accent,
            foreground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#1D4ED8"), ("disabled", "#94A3B8")],
            foreground=[("disabled", "#F8FAFC")],
        )
        style.configure(
            "TCheckbutton",
            background="#FFFFFF",
            foreground="#334155",
        )
        style.map("TCheckbutton", background=[("active", "#FFFFFF")])
        style.configure(
            "Horizontal.TProgressbar",
            background=accent,
            troughcolor="#DBEAFE",
            bordercolor="#DBEAFE",
            lightcolor=accent,
            darkcolor=accent,
            thickness=10,
        )

    def _build_ui(self) -> None:
        self.root.geometry("820x740")
        self.root.minsize(720, 680)
        frame = ttk.Frame(self.root, padding=(24, 14), style="App.TFrame")
        frame.pack(fill=tk.BOTH, expand=True)
        frame.columnconfigure(0, weight=1)

        ttk.Label(frame, text="VietSubOCR", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            frame,
            text="Extract Vietnamese subtitles from your videos",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 10))

        input_card = ttk.LabelFrame(
            frame,
            text="Video and output",
            padding=(16, 6),
            style="Card.TLabelframe",
        )
        input_card.pack(fill=tk.X, pady=(0, 8))
        input_card.columnconfigure(1, weight=1)

        ttk.Label(input_card, text="Video file").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(input_card, textvariable=self.video_path).grid(
            row=0, column=1, sticky="ew", padx=(0, 8), pady=3
        )
        ttk.Button(input_card, text="Browse...", command=self._browse_video).grid(
            row=0, column=2, pady=3
        )

        ttk.Label(input_card, text="SRT output folder").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(input_card, textvariable=self.output_directory).grid(
            row=1, column=1, sticky="ew", padx=(0, 8), pady=3
        )
        ttk.Button(input_card, text="Browse...", command=self._browse_output).grid(
            row=1, column=2, pady=3
        )

        ttk.Label(input_card, text="Crop regions").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=3
        )
        self.crop_button = ttk.Button(
            input_card,
            text="Select on frame...",
            command=self._choose_crop_zones,
        )
        self.crop_button.grid(row=2, column=1, sticky="w", pady=3)
        ttk.Label(
            input_card,
            textvariable=self.crop_status,
            style="CardMuted.TLabel",
        ).grid(row=2, column=2, sticky="e", padx=(10, 0), pady=3)
        ttk.Label(
            input_card,
            text="Selected crop zones override the default bottom-third and full-frame settings.",
            style="CardMuted.TLabel",
            wraplength=700,
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=(3, 1))

        detection_card = ttk.LabelFrame(
            frame,
            text="Detection settings",
            padding=(16, 6),
            style="Card.TLabelframe",
        )
        detection_card.pack(fill=tk.X, pady=(0, 8))
        detection_card.columnconfigure(1, weight=1)
        detection_card.columnconfigure(3, weight=1)

        ttk.Label(detection_card, text="Frames to skip").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(detection_card, textvariable=self.frames_to_skip, width=10).grid(
            row=0, column=1, sticky="w", padx=(0, 18), pady=3
        )
        ttk.Label(detection_card, text="SSIM threshold (%)").grid(
            row=0, column=2, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(detection_card, textvariable=self.ssim_threshold, width=10).grid(
            row=0, column=3, sticky="w", pady=3
        )

        ttk.Label(detection_card, text="Brightness threshold").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(
            detection_card,
            textvariable=self.brightness_threshold,
            width=10,
        ).grid(row=1, column=1, sticky="w", padx=(0, 18), pady=3)
        ttk.Label(detection_card, text="Confidence threshold (%)").grid(
            row=1, column=2, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(
            detection_card,
            textvariable=self.confidence_threshold,
            width=10,
        ).grid(row=1, column=3, sticky="w", pady=3)

        ttk.Label(detection_card, text="Device").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Combobox(
            detection_card,
            textvariable=self.device,
            values=("cpu", "cuda:0"),
            state="readonly",
            width=10,
        ).grid(row=2, column=1, sticky="w", padx=(0, 18), pady=3)
        ttk.Label(
            detection_card,
            text="Leave a threshold blank to disable it",
            style="Muted.TLabel",
        ).grid(row=2, column=2, columnspan=2, sticky="w", pady=3)

        ttk.Checkbutton(
            detection_card,
            text="Detect text in the full frame",
            variable=self.all_regions,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 2))
        self.save_detection_checkbox = ttk.Checkbutton(
            detection_card,
            text="Save frames with boxes",
            variable=self.save_detection_frames,
        )
        self.save_detection_checkbox.grid(
            row=3, column=2, columnspan=2, sticky="w", pady=(4, 2)
        )

        timing_card = ttk.LabelFrame(
            frame,
            text="Subtitle timing",
            padding=(16, 6),
            style="Card.TLabelframe",
        )
        timing_card.pack(fill=tk.X, pady=(0, 8))
        timing_card.columnconfigure(1, weight=1)

        ttk.Label(timing_card, text="Text similarity threshold (%)").grid(
            row=0, column=0, sticky="w", padx=(0, 12), pady=3
        )
        ttk.Entry(
            timing_card,
            textvariable=self.text_similarity_threshold,
            width=10,
        ).grid(row=0, column=1, sticky="w", pady=3)
        ttk.Label(timing_card, text="Maximum merge gap (seconds)").grid(
            row=1, column=0, sticky="w", padx=(0, 12), pady=3
        )
        ttk.Entry(timing_card, textvariable=self.max_merge_gap, width=10).grid(
            row=1, column=1, sticky="w", pady=3
        )

        self.status = tk.StringVar(value="Ready")
        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.pack(fill=tk.X, pady=(2, 10))
        status_row = ttk.Frame(frame, style="App.TFrame")
        status_row.pack(fill=tk.X)
        ttk.Label(status_row, textvariable=self.status, style="Muted.TLabel").pack(
            side=tk.LEFT
        )
        ttk.Label(
            status_row,
            textvariable=self.elapsed_status,
            style="Muted.TLabel",
        ).pack(side=tk.RIGHT)

        self.start_button = ttk.Button(
            frame,
            text="Extract subtitles",
            command=self._start,
            style="Primary.TButton",
        )
        self.start_button.pack(anchor="e", pady=(14, 0))

    def _browse_video(self) -> None:
        selected = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All files", "*.*")]
        )
        if selected:
            if selected != self.video_path.get():
                self.crop_zones = []
                self._update_crop_status()
            self.video_path.set(selected)
            if not self.output_directory.get():
                self.output_directory.set(ntpath.dirname(selected))
            else:
                self.output_directory.set(
                    _match_path_separators(
                        self.output_directory.get(),
                        selected,
                    )
                )

    def _choose_crop_zones(self) -> None:
        video = Path(self.video_path.get())
        if not video.is_file():
            messagebox.showerror("Crop regions", "Select an existing video first.")
            return

        import cv2

        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            capture.release()
            messagebox.showerror("Crop regions", "Could not open the video preview.")
            return

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        success, frame = capture.read()
        if not success:
            capture.release()
            messagebox.showerror("Crop regions", "Could not read a preview frame from the video.")
            return

        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        CropRegionSelector(
            self.root,
            rgb_image,
            capture,
            frame_count,
            fps,
            self.crop_zones,
            self._set_crop_zones,
        )

    def _set_crop_zones(self, crop_zones: list[dict[str, int]]) -> None:
        self.crop_zones = crop_zones
        self._update_crop_status()

    def _update_crop_status(self) -> None:
        count = len(self.crop_zones)
        self.crop_status.set(f"{count} selected" if count else "Default: bottom third")

    def _browse_output(self) -> None:
        initial_directory = (
            self.output_directory.get()
            or ntpath.dirname(self.video_path.get())
        )
        options = {"initialdir": initial_directory} if initial_directory else {}
        selected = filedialog.askdirectory(**options)
        if selected:
            self.output_directory.set(
                _match_path_separators(selected, self.video_path.get())
            )

    def _start(self) -> None:
        video = Path(self.video_path.get())
        output = _srt_output_path(
            self.video_path.get(),
            self.output_directory.get(),
        )
        try:
            frames_to_skip = int(self.frames_to_skip.get())
            ssim_threshold = int(self.ssim_threshold.get())
            brightness_text = self.brightness_threshold.get().strip()
            try:
                brightness_threshold = int(brightness_text) if brightness_text else None
            except ValueError as error:
                raise ValueError(
                    "Brightness threshold must be an integer from 0 to 255."
                ) from error
            confidence_text = self.confidence_threshold.get().strip()
            try:
                confidence_threshold = int(confidence_text) if confidence_text else None
            except ValueError as error:
                raise ValueError(
                    "Confidence threshold must be an integer from 0 to 100."
                ) from error
            try:
                text_similarity_threshold = int(self.text_similarity_threshold.get())
            except ValueError as error:
                raise ValueError(
                    "Text similarity threshold must be an integer from 0 to 100."
                ) from error
            try:
                max_merge_gap_sec = float(self.max_merge_gap.get())
            except ValueError as error:
                raise ValueError(
                    "Maximum merge gap must be a non-negative number."
                ) from error
            if frames_to_skip < 0:
                raise ValueError("Frames to skip must be zero or greater.")
            if not 0 <= ssim_threshold <= 100:
                raise ValueError("SSIM threshold must be between 0 and 100.")
            if brightness_threshold is not None and not 0 <= brightness_threshold <= 255:
                raise ValueError("Brightness threshold must be between 0 and 255.")
            if confidence_threshold is not None and not 0 <= confidence_threshold <= 100:
                raise ValueError("Confidence threshold must be between 0 and 100.")
            if not 0 <= text_similarity_threshold <= 100:
                raise ValueError("Text similarity threshold must be between 0 and 100.")
            if not math.isfinite(max_merge_gap_sec) or max_merge_gap_sec < 0:
                raise ValueError("Maximum merge gap must be a non-negative number.")
            if not video.is_file():
                raise ValueError("Select an existing video file.")
            if self.device.get() not in ("cpu", "cuda:0"):
                raise ValueError("Select cpu or cuda:0.")
        except ValueError as error:
            messagebox.showerror("Invalid settings", str(error))
            return

        self.start_button.configure(state=tk.DISABLED)
        self.crop_button.configure(state=tk.DISABLED)
        self.save_detection_checkbox.configure(state=tk.DISABLED)
        self.progress.configure(value=0)
        self.status.set("Loading models...")
        self._started_at = time.perf_counter()
        self.elapsed_status.set("Elapsed: 00:00:00")
        detection_frames_dir = (
            output.parent / f"{output.stem}_detections"
            if self.save_detection_frames.get()
            else None
        )
        worker = threading.Thread(
            target=self._run_extraction,
            args=(
                video,
                output,
                frames_to_skip,
                ssim_threshold,
                brightness_threshold,
                confidence_threshold,
                text_similarity_threshold,
                max_merge_gap_sec,
                self.device.get(),
                self.all_regions.get(),
                [zone.copy() for zone in self.crop_zones],
                detection_frames_dir,
            ),
            daemon=True,
        )
        worker.start()

    def _run_extraction(
        self,
        video: Path,
        output: Path,
        frames_to_skip: int,
        ssim_threshold: int,
        brightness_threshold: int | None,
        confidence_threshold: int | None,
        text_similarity_threshold: int,
        max_merge_gap_sec: float,
        device: str,
        all_regions: bool,
        crop_zones: list[dict[str, int]],
        detection_frames_dir: Path | None,
    ) -> None:
        try:
            count = extract_subtitles(
                video,
                output,
                frames_to_skip=frames_to_skip,
                ssim_threshold=ssim_threshold,
                brightness_threshold=brightness_threshold,
                confidence_threshold=confidence_threshold,
                text_similarity_threshold=text_similarity_threshold,
                max_merge_gap_sec=max_merge_gap_sec,
                device=device,
                all_regions=all_regions,
                crop_zones=crop_zones,
                progress_callback=lambda current, total: self.messages.put(_Progress(current, total)),
                save_detection_frames_dir=detection_frames_dir,
            )
            self.messages.put(_Finished(count, output, detection_frames_dir))
        except Exception as error:
            self.messages.put(_Failed(error))

    def _poll_messages(self) -> None:
        if self._started_at is not None:
            elapsed = int(time.perf_counter() - self._started_at)
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            self.elapsed_status.set(f"Elapsed: {hours:02}:{minutes:02}:{seconds:02}")

        while True:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                break

            if isinstance(message, _Progress):
                if message.total > 0:
                    self.progress.configure(value=min(100, message.current / message.total * 100))
                self.status.set(f"Processing at {message.current:.1f}s / {message.total:.1f}s")
            elif isinstance(message, _Finished):
                self.start_button.configure(state=tk.NORMAL)
                self.crop_button.configure(state=tk.NORMAL)
                self.save_detection_checkbox.configure(state=tk.NORMAL)
                self.progress.configure(value=100)
                self.status.set(f"Finished: {message.count} subtitle(s)")
                self._started_at = None
                details = f"Saved {message.count} subtitle(s) to:\n{message.output}"
                if message.detection_frames_dir is not None:
                    details += (
                        "\n\nFrames with detected boxes (if any) are saved to:\n"
                        f"{message.detection_frames_dir}"
                    )
                messagebox.showinfo("VietSubOCR", details)
            elif isinstance(message, _Failed):
                self.start_button.configure(state=tk.NORMAL)
                self.crop_button.configure(state=tk.NORMAL)
                self.save_detection_checkbox.configure(state=tk.NORMAL)
                self.status.set("Extraction failed")
                self._started_at = None
                messagebox.showerror("VietSubOCR error", str(message.error))

        self.root.after(100, self._poll_messages)


def main() -> None:
    root = tk.Tk()
    SubOCRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
