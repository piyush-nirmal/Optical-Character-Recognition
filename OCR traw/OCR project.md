# OCR Project

A comprehensive OCR (Optical Character Recognition) pipeline that extracts text from images and PDFs using multiple engines with advanced preprocessing capabilities.

## Project Description

This OCR project provides a flexible command-line tool for extracting text from various document formats including images (JPG, PNG, TIFF) and PDFs. It supports multiple OCR engines and offers extensive preprocessing options to improve accuracy on challenging documents like handwritten text, low-quality scans, and multilingual content.

### Key Features
- **Multi-Engine Support**: Tesseract OCR and EasyOCR engines
- **PDF Processing**: Convert PDF pages to images and process sequentially
- **Advanced Preprocessing**: Denoising, adaptive thresholding, scaling, and inversion
- **Multilingual Support**: English, Hindi, and other Indian languages
- **GPU Acceleration**: CUDA support for faster processing with EasyOCR
- **Configurable Parameters**: Fine-tune OCR settings for different document types

## Libraries Used

### Core Dependencies
- **opencv-python** (≥4.8.0): Image preprocessing, denoising, thresholding, and scaling
- **pytesseract** (≥0.3.10): Python wrapper for Google's Tesseract OCR engine
- **PyMuPDF** (≥1.24.0): PDF processing and page-to-image conversion
- **Pillow** (≥10.0.0): Image manipulation and format conversion
- **numpy** (≥1.24.0): Numerical operations and array processing

### Optional Dependencies
- **easyocr** (≥1.7.1): Alternative OCR engine with better handwriting support
- **torch** (≥2.2.0): PyTorch for EasyOCR's neural network models (CPU/GPU)
- **jiwer** (optional): For measuring OCR accuracy (WER/CER)

## File Structure
- `ocr_pipeline.py`: Main OCR pipeline with CLI interface
- `requirements.txt`: Python package dependencies
- `test_generate_image.py`: Utility to create test images
- `README.md`: Detailed usage documentation
- `OCR project.md`: This project overview

## Quick Start
1. Install dependencies: `pip install -r requirements.txt`
2. Install Tesseract OCR on your system
3. Run OCR: `python ocr_pipeline.py "document.pdf" --engine easyocr --gpu`

## Use Cases
- Document digitization and text extraction
- Handwritten text recognition
- Multilingual document processing
- Batch processing of scanned documents
- Academic and research document analysis
