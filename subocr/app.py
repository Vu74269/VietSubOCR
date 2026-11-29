from __future__ import annotations

import math
import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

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


class SubOCRApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SubOCR - Vietnamese subtitle extractor")
        self.root.geometry("680x390")
        self.messages: queue.Queue[_AppMessage] = queue.Queue()
        self.video_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.sample_interval = tk.StringVar(value="0.5")
        self.device = tk.StringVar(value="cpu")
        self.all_regions = tk.BooleanVar(value=False)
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

        ttk.Label(frame, text="Frame interval (seconds)").grid(row=2, column=0, sticky="w", pady=6)
        ttk.Entry(frame, textvariable=self.sample_interval, width=12).grid(row=2, column=1, sticky="w", padx=8)

        ttk.Label(frame, text="Device").grid(row=3, column=0, sticky="w", pady=6)
        ttk.Combobox(
            frame,
            textvariable=self.device,
            values=("cpu", "cuda:0"),
            state="readonly",
            width=10,
        ).grid(row=3, column=1, sticky="w", padx=8)
        ttk.Checkbutton(
            frame,
            text="Detect text in the full frame",
            variable=self.all_regions,
        ).grid(row=4, column=1, sticky="w", padx=8, pady=4)

        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(14, 8))
        self.status = tk.StringVar(value="Ready")
        ttk.Label(frame, textvariable=self.status).grid(row=6, column=0, columnspan=3, sticky="w")
        self.start_button = ttk.Button(frame, text="Extract subtitles", command=self._start)
        self.start_button.grid(row=7, column=0, columnspan=3, pady=16)
        ttk.Label(
            frame,
            text="Uses PaddleOCR for text detection and the VietOCR anime-subtitle checkpoint from Hugging Face.",
            wraplength=620,
        ).grid(row=8, column=0, columnspan=3, sticky="w")

    def _browse_video(self) -> None:
        selected = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All files", "*.*")]
        )
        if selected:
            self.video_path.set(selected)
            if not self.output_path.get():
                self.output_path.set(str(Path(selected).with_suffix(".srt")))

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
            interval = float(self.sample_interval.get())
            if not math.isfinite(interval) or interval <= 0:
                raise ValueError("Frame interval must be a finite number greater than zero.")
            if not video.is_file():
                raise ValueError("Select an existing video file.")
            if self.device.get() not in ("cpu", "cuda:0"):
                raise ValueError("Select cpu or cuda:0.")
        except ValueError as error:
            messagebox.showerror("Invalid settings", str(error))
            return

        self.start_button.configure(state=tk.DISABLED)
        self.progress.configure(value=0)
        self.status.set("Loading models...")
        worker = threading.Thread(
            target=self._run_extraction,
            args=(video, output, interval, self.device.get(), self.all_regions.get()),
            daemon=True,
        )
        worker.start()

    def _run_extraction(
        self,
        video: Path,
        output: Path,
        interval: float,
        device: str,
        all_regions: bool,
    ) -> None:
        try:
            count = extract_subtitles(
                video,
                output,
                sample_interval=interval,
                device=device,
                all_regions=all_regions,
                progress_callback=lambda current, total: self.messages.put(_Progress(current, total)),
            )
            self.messages.put(_Finished(count, output))
        except Exception as error:
            self.messages.put(_Failed(error))

    def _poll_messages(self) -> None:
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
                self.progress.configure(value=100)
                self.status.set(f"Finished: {message.count} subtitle(s)")
                messagebox.showinfo("SubOCR", f"Saved {message.count} subtitle(s) to:\n{message.output}")
            elif isinstance(message, _Failed):
                self.start_button.configure(state=tk.NORMAL)
                self.status.set("Extraction failed")
                messagebox.showerror("SubOCR error", str(message.error))

        self.root.after(100, self._poll_messages)


def main() -> None:
    root = tk.Tk()
    SubOCRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
