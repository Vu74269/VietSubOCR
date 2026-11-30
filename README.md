# VietSubOCR

VietSubOCR extracts hardcoded Vietnamese subtitles from video files. It uses
PaddleOCR's text-detection model to locate text boxes and the anime-subtitle
VietOCR checkpoint from Hugging Face to recognize each box. By default, VietSubOCR
crops the bottom third of each frame before text detection. Each crop is scaled
to a maximum width of 720 pixels and a minimum short side of 64 pixels.

## Requirements

- Python 3.10 or newer
- Dependencies from `requirements.txt`

Install the CPU dependencies with:

```powershell
# Run from the SubOCR directory
python -m pip install -r requirements.txt
```

On the first run, VietSubOCR downloads the VietOCR configuration and checkpoint from
[Vu74269/vietocr-animesub-finetune-v2](https://huggingface.co/Vu74269/vietocr-animesub-finetune-v2)
and PaddleOCR's detection model. Hugging Face caches both VietOCR files locally
for subsequent runs. The requirements above install CPU builds by default;
choose `cpu` in the GUI to run on CPU. VietSubOCR disables Paddle's CPU oneDNN path
to avoid a PIR inference compatibility error.

For GPU inference, install CUDA-enabled PyTorch and PaddlePaddle builds
compatible with your NVIDIA driver using the official installation guides
([PyTorch](https://pytorch.org/get-started/locally/) and
[PaddlePaddle](https://www.paddlepaddle.org.cn/install/)). Both frameworks need
CUDA-enabled builds. Then choose `cuda:0` in the GUI. VietSubOCR checks both
frameworks before starting and reports which one lacks CUDA support.

## Run the GUI

From the repository parent directory:

```powershell
python -m SubOCR.subocr.app
```

Or, from this directory:

```powershell
python -m subocr.app
```

Choose a video and an output folder, then click **Extract subtitles**. The SRT
file is named after the video and saved in the selected folder. By default,
the output folder is the video's folder.
The GUI shows elapsed processing time next to the status and keeps the final
time visible when extraction finishes or fails.
Use **Select on frame...** to draw one or two crop regions; only those regions
are sent to OCR. Use the frame slider or **Previous frame** / **Next frame** to
preview other points in the video; selected regions stay in the same position
while previewing. Selected regions override the default bottom-third crop and
the full-frame option. Without crop regions, enable full-frame detection if
subtitles may appear outside the bottom third of the picture.
Enable **Save frames with boxes** to export full-size video frames with
detected bounding boxes drawn in green. The images go beside the SRT in a
`<srt-stem>_detections` folder as JPEGs; frames without detections are not
saved. Enabling this option limits the detection batch to four frames to bound
memory use.
The **Brightness threshold (0-255)** defaults to `100` and masks darker pixels
before detection and OCR; leave it blank to disable the filter.
The **Confidence threshold (%)** defaults to `75` and discards text-box results
whose VietOCR average token probability is below the selected percentage.
Leave it blank to keep all non-empty recognitions. This score is per text box
and is not directly comparable to VideOCR's PaddleOCR word confidence.
The text similarity threshold and maximum merge gap control how nearby,
similar frame results are combined. Their defaults, 80% and 0.1 seconds,
match VideOCR. The most frequent text in a merged segment is kept; ties are
resolved by average VietOCR confidence.

## Run the command line

From this directory:

```powershell
python -m subocr.cli --video "D:\Videos\input.mp4" --output "D:\Videos\input.srt"
```

Useful options:

- `--frames-to-skip 1`: skip this many decoded frames between OCR candidates;
  `0` processes every frame.
- `--ssim-threshold 94`: skip OCR when SSIM for consecutive sampled subtitle
  regions exceeds this percentage. `100` disables SSIM filtering.
- `--brightness-threshold 100`: black out pixels whose grayscale brightness is
  at or below the selected threshold before detection and OCR. Omit the option
  to use the default; set it to `0` to disable the filter. It is most useful
  for bright subtitles on dark scenes.
- `--confidence-threshold 75`: discard VietOCR text-box results below the
  selected confidence percentage. Omit the option to use the default; set it
  to `0` to disable confidence filtering.
- `--text-similarity-threshold 80`: minimum text similarity percentage for
  merging OCR results across frames.
- `--max-merge-gap 0.1`: maximum gap in seconds for merging similar results.
- `--crop-zone X,Y,WIDTH,HEIGHT`: limit OCR to a frame region in pixels; repeat
  the option for a second region. At most two zones are allowed.
- `--device cpu` or `--device cuda:0`
- `--all-regions`: detect text in the full frame.
- `--save-detections`: save full-size frames with detected boxes to a
  `<srt-stem>_detections` folder beside the SRT output.

The default settings match VideOCR's `frames_to_skip=1` and
`ssim_threshold=94`. When consecutive sampled frames are visually similar,
VietSubOCR reuses the last recognized text to preserve subtitle timing and keeps
the current caption continuous across that visually confirmed interval.
Non-similar detection inputs are stitched into a grid per crop zone, up to
three columns and ten rows on a 1500x1500 canvas, then detected in one
PaddleOCR call. Results are mapped back to their original crop regions before
recognition.
