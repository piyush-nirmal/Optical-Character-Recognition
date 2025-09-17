## OCR Pipeline (OpenCV + Tesseract)

A lightweight OCR pipeline that preprocesses images with OpenCV and extracts text using Tesseract via `pytesseract`. Supports multiple languages (e.g., English + Hindi) and configurable preprocessing.

### 1) Project contents
- `ocr_pipeline.py`: CLI for preprocessing + OCR
- `requirements.txt`: Python dependencies
- `test_generate_image.py`: Small helper to generate a test image

### 2) Prerequisites
- Python 3.9+ recommended
- Tesseract OCR installed
  - Windows: download and install from `https://github.com/tesseract-ocr/tesseract` (typical path: `C:\Program Files\Tesseract-OCR\tesseract.exe`)
  - Ensure language data files are installed for languages you plan to use (e.g., English, Hindi)

### 3) Install Python dependencies
```bash
python -m pip install -r requirements.txt
```

### 4) Basic usage
- If Tesseract is on PATH:
```bash
python ocr_pipeline.py "path/to/image.jpg" --lang eng
```

- If Tesseract is not on PATH (Windows typical):
```bash
python ocr_pipeline.py "path/to/image.jpg" --lang eng --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
```

- Save extracted text to a file:
```bash
python ocr_pipeline.py "path/to/image.jpg" --lang eng --out extracted.txt
```

### 5) Multilingual OCR (e.g., English + Hindi)
```bash
python ocr_pipeline.py "path/to/image.jpg" --lang "eng+hin" --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
```
Make sure the corresponding `.traineddata` files are installed in your Tesseract `tessdata` folder.

### 6) Helpful flags (preprocessing + Tesseract)
The script exposes knobs to tune recognition depending on image quality and layout:

- `--psm <int>`: Tesseract page segmentation mode (default: 6)
- `--oem <int>`: Tesseract engine mode (default: 3)
- `--no-thresh`: Disable adaptive thresholding
- `--no-invert`: Disable inversion (by default we invert to dark text on light background)
- `--scale <float>`: Resize factor before OCR (e.g., 1.5 or 2.0 helps small text)
- `--denoise <int>`: Strength for non-local means denoising (default: 30)

Example (tuned for a screenshot):
```bash
python ocr_pipeline.py "path/to/screenshot.png" \
  --lang eng --psm 6 --oem 3 --no-invert --no-thresh --scale 1.5 \
  --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe" --out screenshot_ocr.txt
```

### 7) Test the pipeline quickly
Generate a small test image and run OCR on it:
```bash
python test_generate_image.py
python ocr_pipeline.py ./test_ocr.png --lang eng --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
```

### 8) Measuring accuracy (optional)
If you have reference text for an image, compute WER/CER using `jiwer`:
```bash
python -m pip install jiwer --quiet
python - << "PY"
from jiwer import wer, cer
ref = """<paste correct text here>"""
hyp = open("extracted.txt", "r", encoding="utf-8").read()
print("WER:", wer(ref, hyp))
print("CER:", cer(ref, hyp))
PY
```

### 9) Troubleshooting
- Empty or garbled output:
  - Try toggling `--no-thresh` / `--no-invert`
  - Increase `--scale` to 1.5–2.0 for small text
  - Switch `--psm` among 3, 6, 11, or 13 depending on layout
  - Ensure correct `--lang` and the language data files are installed

- Windows quoting/paths:
  - Always wrap paths with spaces in quotes: "C:\\path\\with space\\image.png"

- Encoding when viewing text (PowerShell):
```powershell
$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
type .\extracted.txt
```

### 10) Notes
- Best results typically come from clean, 300–400 DPI scans with clear contrast.
- For complex layouts (tables, multi-column), consider augmenting with layout analysis tools.

