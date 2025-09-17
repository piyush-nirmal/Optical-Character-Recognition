import argparse
import os
from typing import List, Optional
import cv2
import numpy as np
from PIL import Image
import pytesseract
import fitz  # PyMuPDF


def preprocess_image(
	image_path: str,
	apply_threshold: bool = True,
	apply_invert: bool = True,
	scale: float = 1.0,
	denoise_strength: int = 30,
) -> np.ndarray:
	"""
	Load and preprocess the image for OCR.

	Steps:
	- Read image
	- Convert to grayscale
	- Denoise
	- Adaptive threshold (binarize)
	- Invert for darker text on white background

	Returns an 8-bit single-channel numpy array ready for OCR.
	"""
	img = cv2.imread(image_path)
	if img is None:
		raise FileNotFoundError(f"Unable to read image at: {image_path}")

	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

	# Denoise (Non-local Means). Tune h for stronger/weaker denoising.
	denoised = cv2.fastNlMeansDenoising(
		gray,
		None,
		h=denoise_strength,
		templateWindowSize=7,
		searchWindowSize=21,
	)

	processed = denoised

	# Optional adaptive threshold for robust binarization on uneven lighting
	if apply_threshold:
		processed = cv2.adaptiveThreshold(
			processed,
			255,
			cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
			cv2.THRESH_BINARY,
			11,
			2,
		)

	# Optional invert: Tesseract usually prefers dark text on light background
	if apply_invert:
		processed = cv2.bitwise_not(processed)

	# Optional upscale to improve recognition of small text
	if scale and abs(scale - 1.0) > 1e-3:
		height, width = processed.shape[:2]
		processed = cv2.resize(
			processed,
			(int(width * scale), int(height * scale)),
			interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
		)

	return processed


def _parse_easyocr_langs(languages: str) -> List[str]:
	"""Map Tesseract-style codes to EasyOCR codes and split into a list."""
	mapping = {
		"eng": "en",
		"hin": "hi",
		"mar": "mr",
		"ben": "bn",
		"guj": "gu",
		"kan": "kn",
		"mal": "ml",
		"tam": "ta",
		"tel": "te",
		"pan": "pa",
	}
	lst: List[str] = []
	for part in languages.split("+"):
		part = part.strip()
		lst.append(mapping.get(part, part))
	return lst or ["en"]


def run_ocr_pipeline(
	image_path: str,
	languages: str = "eng",
	tesseract_cmd: Optional[str] = None,
	psm: int = 6,
	oem: int = 3,
	apply_threshold: bool = True,
	apply_invert: bool = True,
	scale: float = 1.0,
	denoise_strength: int = 30,
	engine: str = "tesseract",
	use_gpu: Optional[bool] = None,
) -> str:
	"""
	Orchestrates the image preprocessing and OCR for a single document.

	Parameters:
	- image_path: Path to the input document image
	- languages: Tesseract languages, e.g., "eng", "eng+hin" (English + Hindi)
	- tesseract_cmd: Optional path to tesseract executable (useful on Windows)

	Returns extracted text.
	"""
	# Optionally set the Tesseract executable location
	if tesseract_cmd:
		pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
	elif os.name == "nt":
		# Best-effort default on Windows if installed in default location
		default_path = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
		if os.path.exists(default_path):
			pytesseract.pytesseract.tesseract_cmd = default_path

	def ocr_ndarray(img_nd: np.ndarray) -> str:
		if engine == "tesseract":
			pil_img = Image.fromarray(img_nd)
			config = f"--psm {psm} --oem {oem}"
			return pytesseract.image_to_string(pil_img, lang=languages, config=config)
		elif engine == "easyocr":
			# Lazy import to avoid dependency if unused
			import easyocr  # type: ignore
			try:
				import torch  # type: ignore
				cuda_available = bool(torch.cuda.is_available())
			except Exception:
				cuda_available = False
			easy_langs = _parse_easyocr_langs(languages)
			# Ensure 3-channel RGB
			if len(img_nd.shape) == 2:
				img_rgb = cv2.cvtColor(img_nd, cv2.COLOR_GRAY2RGB)
			else:
				img_rgb = cv2.cvtColor(img_nd, cv2.COLOR_BGR2RGB)
			reader = easyocr.Reader(easy_langs, gpu=cuda_available if use_gpu is None else use_gpu)
			lines = reader.readtext(img_rgb, detail=False, paragraph=True)
			return "\n".join(lines)
		else:
			raise ValueError(f"Unsupported engine: {engine}")

	# If input is a PDF, render each page to an image and OCR sequentially
	if image_path.lower().endswith(".pdf"):
		texts: List[str] = []
		doc = fitz.open(image_path)
		try:
			# Use 2x zoom (~ 144 DPI if source is 72 DPI) for better small text
			matrix = fitz.Matrix(2.0, 2.0)
			for page_index in range(len(doc)):
				page = doc[page_index]
				pix = page.get_pixmap(matrix=matrix, alpha=False)
				# Convert to numpy array (RGB) then to OpenCV BGR/GRAY pipeline
				img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
				img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
				# Write to temp-like array processing via preprocess_image API path expects a path
				# Save to memory by adapting preprocess to accept ndarray? Keep using current API by temporary write avoided; instead replicate preprocessing on ndarray
				gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
				denoised = cv2.fastNlMeansDenoising(
					gray, None, h=denoise_strength, templateWindowSize=7, searchWindowSize=21
				)
				processed = denoised
				if apply_threshold:
					processed = cv2.adaptiveThreshold(
						processed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
					)
				if apply_invert:
					processed = cv2.bitwise_not(processed)
				if scale and abs(scale - 1.0) > 1e-3:
					h, w = processed.shape[:2]
					processed = cv2.resize(
						processed,
						(int(w * scale), int(h * scale)),
						interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
					)
				texts.append(ocr_ndarray(processed))
			return "\n\f\n".join(texts)
		finally:
			doc.close()

	# Otherwise assume it is an image path
	processed = preprocess_image(
		image_path=image_path,
		apply_threshold=apply_threshold,
		apply_invert=apply_invert,
		scale=scale,
		denoise_strength=denoise_strength,
	)
	return ocr_ndarray(processed)


def main() -> None:
	parser = argparse.ArgumentParser(description="OCR pipeline with OpenCV preprocessing and Tesseract")
	parser.add_argument("image", help="Path to the input image file")
	parser.add_argument(
		"--lang",
		default="eng",
		help="Tesseract languages (e.g., 'eng', 'eng+hin' for English+Hindi)",
	)
	parser.add_argument("--psm", type=int, default=6, help="Tesseract page segmentation mode (default: 6)")
	parser.add_argument("--oem", type=int, default=3, help="Tesseract OCR Engine mode (default: 3)")
	parser.add_argument("--no-thresh", action="store_true", help="Disable adaptive thresholding")
	parser.add_argument("--no-invert", action="store_true", help="Disable color inversion")
	parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for resizing before OCR")
	parser.add_argument("--denoise", type=int, default=30, help="Denoise strength (h) for fastNlMeansDenoising")
	parser.add_argument("--engine", choices=["tesseract", "easyocr"], default="tesseract", help="OCR engine to use")
	parser.add_argument("--gpu", dest="gpu", action="store_true", help="Force GPU for EasyOCR if available")
	parser.add_argument("--no-gpu", dest="gpu", action="store_false", help="Force CPU for EasyOCR")
	parser.set_defaults(gpu=None)
	parser.add_argument(
		"--tesseract-cmd",
		default=None,
		help="Optional full path to tesseract executable (Windows users may need this)",
	)
	parser.add_argument(
		"--out",
		default=None,
		help="Optional path to save extracted text (.txt). If omitted, prints to stdout.",
	)
	args = parser.parse_args()

	text = run_ocr_pipeline(
		args.image,
		languages=args.lang,
		tesseract_cmd=args.tesseract_cmd,
		psm=args.psm,
		oem=args.oem,
		apply_threshold=not args.no_thresh,
		apply_invert=not args.no_invert,
		scale=args.scale,
		denoise_strength=args.denoise,
		engine=args.engine,
		use_gpu=args.gpu,
	)

	if args.out:
		# Ensure parent directory exists
		os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
		with open(args.out, "w", encoding="utf-8") as f:
			f.write(text)
	else:
		print(text)


if __name__ == "__main__":
	main()


