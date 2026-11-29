from __future__ import annotations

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


@dataclass
class _Failed:
    error: Exception


_AppMessage = _Progress | _Finished | _Failed


class CropRegionSelector:
    def __init__(
        self,
        root: tk.Tk,
        rgb_image: Any,
        crop_zones: list[dict[str, int]],
        on_save: Callable[[list[dict[str, int]]], None],
    ) -> None:
        self.rgb_image = rgb_image
        self.image_height, self.image_width = rgb_image.shape[:2]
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
        self.drag_start: tuple[int, int] | None = None
        self.drag_item: int | None = None

        self.window = tk.Toplevel(root)
        self.window.title("Select crop regions")
        self.window.transient(root)
        ttk.Label(
            self.window,
            text="Drag to select up to two regions. These areas will be OCR'd on every frame.",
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

        controls = ttk.Frame(self.window, padding=10)
        controls.pack(fill=tk.X)
        self.status = tk.StringVar()
        ttk.Label(controls, textvariable=self.status).pack(side=tk.LEFT, expand=True, anchor="w")
        ttk.Button(controls, text="Clear all", command=self._clear).pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Cancel", command=self.window.destroy).pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Use zones", command=self._save).pack(side=tk.LEFT, padx=4)
        self._redraw()
        self.window.grab_set()

    def _clamped_point(self, event: tk.Event) -> tuple[int, int]:
        x = min(max(event.x, 0), self.display_width - 1)
        y = min(max(event.y, 0), self.display_height - 1)
        return x, y

    def _start_selection(self, event: tk.Event) -> None:
        if len(self.zones) >= 2:
            self.status.set("Maximum two regions. Clear all to redraw.")
            return
        self.drag_start = self._clamped_point(event)
        self.drag_item = self.canvas.create_rectangle(
            *self.drag_start,
            *self.drag_start,
            outline="#00ff00",
            width=2,
        )

    def _update_selection(self, event: tk.Event) -> None:
        if self.drag_start is not None and self.drag_item is not None:
            self.canvas.coords(self.drag_item, *self._clamped_point(event))

    def _finish_selection(self, event: tk.Event) -> None:
        if self.drag_start is None:
            return
        x0, y0 = self.drag_start
        x1, y1 = self._clamped_point(event)
        self.drag_start = None
        self.drag_item = None

        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        x = max(0, round(left * self.scale_x))
        y = max(0, round(top * self.scale_y))
        right_px = min(self.image_width, round((right + 1) * self.scale_x))
        bottom_px = min(self.image_height, round((bottom + 1) * self.scale_y))
        width = right_px - x
        height = bottom_px - y
        if width < 8 or height < 8:
            self.status.set("Region must be at least 8x8 pixels.")
            self._redraw()
            return

        self.zones.append({"x": x, "y": y, "width": width, "height": height})
        self._redraw()

    def _redraw(self) -> None:
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        colors = ("#00ff00", "#00bfff")
        for index, zone in enumerate(self.zones):
            x0 = zone["x"] / self.scale_x
            y0 = zone["y"] / self.scale_y
            x1 = (zone["x"] + zone["width"]) / self.scale_x
            y1 = (zone["y"] + zone["height"]) / self.scale_y
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=colors[index], width=2)
            self.canvas.create_text(
                x0 + 5,
                y0 + 5,
                text=str(index + 1),
                fill=colors[index],
                anchor="nw",
            )
        self.status.set(f"{len(self.zones)} of 2 crop regions selected")

    def _clear(self) -> None:
        self.zones.clear()
        self._redraw()

    def _save(self) -> None:
        self.on_save([zone.copy() for zone in self.zones])
        self.window.destroy()


class SubOCRApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SubOCR - Vietnamese subtitle extractor")
        self.root.geometry("700x470")
        self.messages: queue.Queue[_AppMessage] = queue.Queue()
        self.video_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.frames_to_skip = tk.StringVar(value="1")
        self.ssim_threshold = tk.StringVar(value="94")
        self.device = tk.StringVar(value="cpu")
        self.all_regions = tk.BooleanVar(value=False)
        self.crop_zones: list[dict[str, int]] = []
        self.crop_status = tk.StringVar(value="Default: bottom third")
        self.elapsed_status = tk.StringVar(value="Elapsed: 00:00:00")
        self._started_at: float | None = None
        self._build_ui()
        self.root.after(100, self._poll_messages)

    def _build_ui(self) -> None:
        frame = ttk.Frame(self.root, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Video").grid(row=0, column=0, sticky="w", pady=6)
        ttk.Entry(frame, textvariable=self.video_path).grid(row=0, column=1, sticky="ew", padx=8)
        ttk.Button(frame, text="Browse...", command=self._browse_video).grid(row=0, column=2)

        ttk.Label(frame, text="SRT output").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Entry(frame, textvariable=self.output_path).grid(row=1, column=1, sticky="ew", padx=8)
        ttk.Button(frame, text="Browse...", command=self._browse_output).grid(row=1, column=2)

        ttk.Label(frame, text="Crop regions").grid(row=2, column=0, sticky="w", pady=6)
        self.crop_button = ttk.Button(frame, text="Select on frame...", command=self._choose_crop_zones)
        self.crop_button.grid(row=2, column=1, sticky="w", padx=8)
        ttk.Label(frame, textvariable=self.crop_status).grid(row=2, column=2, sticky="w")

        ttk.Label(frame, text="Frames to skip").grid(row=3, column=0, sticky="w", pady=6)
        ttk.Entry(frame, textvariable=self.frames_to_skip, width=12).grid(row=3, column=1, sticky="w", padx=8)

        ttk.Label(frame, text="SSIM threshold (%)").grid(row=4, column=0, sticky="w", pady=6)
        ttk.Entry(frame, textvariable=self.ssim_threshold, width=12).grid(row=4, column=1, sticky="w", padx=8)

        ttk.Label(frame, text="Device").grid(row=5, column=0, sticky="w", pady=6)
        ttk.Combobox(
            frame,
            textvariable=self.device,
            values=("cpu", "cuda:0"),
            state="readonly",
            width=10,
        ).grid(row=5, column=1, sticky="w", padx=8)
        ttk.Checkbutton(
            frame,
            text="Detect text in the full frame",
            variable=self.all_regions,
        ).grid(row=6, column=1, sticky="w", padx=8, pady=4)

        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(14, 8))
        self.status = tk.StringVar(value="Ready")
        ttk.Label(frame, textvariable=self.status).grid(row=8, column=0, columnspan=2, sticky="w")
        ttk.Label(frame, textvariable=self.elapsed_status).grid(row=8, column=2, sticky="e")
        self.start_button = ttk.Button(frame, text="Extract subtitles", command=self._start)
        self.start_button.grid(row=9, column=0, columnspan=3, pady=16)
        ttk.Label(
            frame,
            text="Selected crop zones override the bottom-third default and full-frame option.",
            wraplength=620,
        ).grid(row=10, column=0, columnspan=3, sticky="w")

    def _browse_video(self) -> None:
        selected = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All files", "*.*")]
        )
        if selected:
            if selected != self.video_path.get():
                self.crop_zones = []
                self._update_crop_status()
            self.video_path.set(selected)
            if not self.output_path.get():
                self.output_path.set(str(Path(selected).with_suffix(".srt")))

    def _choose_crop_zones(self) -> None:
        video = Path(self.video_path.get())
        if not video.is_file():
            messagebox.showerror("Crop regions", "Select an existing video first.")
            return

        import cv2

        capture = cv2.VideoCapture(str(video))
        try:
            success, frame = capture.read()
        finally:
            capture.release()
        if not success:
            messagebox.showerror("Crop regions", "Could not read a preview frame from the video.")
            return

        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        CropRegionSelector(self.root, rgb_image, self.crop_zones, self._set_crop_zones)

    def _set_crop_zones(self, crop_zones: list[dict[str, int]]) -> None:
        self.crop_zones = crop_zones
        self._update_crop_status()

    def _update_crop_status(self) -> None:
        count = len(self.crop_zones)
        self.crop_status.set(f"{count} selected" if count else "Default: bottom third")

    def _browse_output(self) -> None:
        selected = filedialog.asksaveasfilename(
            defaultextension=".srt",
            filetypes=[("SubRip subtitles", "*.srt")],
        )
        if selected:
            self.output_path.set(selected)

    def _start(self) -> None:
        video = Path(self.video_path.get())
        output = Path(self.output_path.get()) if self.output_path.get() else video.with_suffix(".srt")
        try:
            frames_to_skip = int(self.frames_to_skip.get())
            ssim_threshold = int(self.ssim_threshold.get())
            if frames_to_skip < 0:
                raise ValueError("Frames to skip must be zero or greater.")
            if not 0 <= ssim_threshold <= 100:
                raise ValueError("SSIM threshold must be between 0 and 100.")
            if not video.is_file():
                raise ValueError("Select an existing video file.")
            if self.device.get() not in ("cpu", "cuda:0"):
                raise ValueError("Select cpu or cuda:0.")
        except ValueError as error:
            messagebox.showerror("Invalid settings", str(error))
            return

        self.start_button.configure(state=tk.DISABLED)
        self.crop_button.configure(state=tk.DISABLED)
        self.progress.configure(value=0)
        self.status.set("Loading models...")
        self._started_at = time.perf_counter()
        self.elapsed_status.set("Elapsed: 00:00:00")
        worker = threading.Thread(
            target=self._run_extraction,
            args=(
                video,
                output,
                frames_to_skip,
                ssim_threshold,
                self.device.get(),
                self.all_regions.get(),
                [zone.copy() for zone in self.crop_zones],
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
        device: str,
        all_regions: bool,
        crop_zones: list[dict[str, int]],
    ) -> None:
        try:
            count = extract_subtitles(
                video,
                output,
                frames_to_skip=frames_to_skip,
                ssim_threshold=ssim_threshold,
                device=device,
                all_regions=all_regions,
                crop_zones=crop_zones,
                progress_callback=lambda current, total: self.messages.put(_Progress(current, total)),
            )
            self.messages.put(_Finished(count, output))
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
                self.progress.configure(value=100)
                self.status.set(f"Finished: {message.count} subtitle(s)")
                self._started_at = None
                messagebox.showinfo("SubOCR", f"Saved {message.count} subtitle(s) to:\n{message.output}")
            elif isinstance(message, _Failed):
                self.start_button.configure(state=tk.NORMAL)
                self.crop_button.configure(state=tk.NORMAL)
                self.status.set("Extraction failed")
                self._started_at = None
                messagebox.showerror("SubOCR error", str(message.error))

        self.root.after(100, self._poll_messages)


def main() -> None:
    root = tk.Tk()
    SubOCRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
