import cv2
import numpy as np
import easyocr

# run the OCR model

reader = easyocr.Reader(['en'], gpu=True)

def preprocess_image(image_bgr):
    """Grayscale + denoise only. No adaptive thresholding —
    it was found to destroy handwritten strokes on textured/watermarked cheques."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    return denoised


def run_ocr(image_bgr):
    """
    Returns ALL OCR results, including low-confidence ones.
    Confidence filtering is deferred to the Extractor, which can apply
    field-specific thresholds instead of one global cutoff.
    """
    processed = preprocess_image(image_bgr)
    results = reader.readtext(processed)

    output = []
    for bbox, text, confidence in results:
        output.append({
            'text': text,
            'bbox': bbox,
            'confidence': confidence
        })
    return output