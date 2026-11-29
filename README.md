# SubOCR

SubOCR extracts hardcoded Vietnamese subtitles from video files. It uses
PaddleOCR's text-detection model to locate text boxes and the anime-subtitle
VietOCR checkpoint from Hugging Face to recognize each box. The default scans
the lower part of the frame, where subtitles usually appear.

## Requirements

- Python 3.10 or newer
- Dependencies from `requirements.txt`

Install the CPU dependencies with:

```powershell
# Run from the SubOCR directory
python -m pip install -r requirements.txt
```

On the first run, SubOCR downloads the VietOCR configuration and checkpoint from
[Vu74269/vietocr-animesub-finetune-v2](https://huggingface.co/Vu74269/vietocr-animesub-finetune-v2)
and PaddleOCR's detection model. Hugging Face caches both VietOCR files locally
for subsequent runs. The requirements above install CPU builds by default;
choose `cpu` in the GUI to run on CPU. SubOCR disables Paddle's CPU oneDNN path
to avoid a PIR inference compatibility error.

For GPU inference, install CUDA-enabled PyTorch and PaddlePaddle builds
compatible with your NVIDIA driver using the official installation guides
([PyTorch](https://pytorch.org/get-started/locally/) and
[PaddlePaddle](https://www.paddlepaddle.org.cn/install/)). Both frameworks need
CUDA-enabled builds. Then choose `cuda:0` in the GUI. SubOCR checks both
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

Choose a video and output `.srt` file, then click **Extract subtitles**.
Enable full-frame detection if subtitles may appear outside the lower part of
the picture.

## Run the command line

From this directory:

```powershell
python -m subocr.cli --video "D:\Videos\input.mp4" --output "D:\Videos\input.srt"
```

Useful options:

- `--sample-interval 0.5`: seconds between analyzed frames; smaller values
  improve timing and can increase processing time.
- `--device cpu` or `--device cuda:0`
- `--all-regions`: detect text in the full frame.
