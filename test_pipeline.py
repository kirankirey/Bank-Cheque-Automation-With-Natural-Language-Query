# test_pipeline.py
import cv2
from ocr_engine import run_ocr
from extractor import extract_fields

IMAGE_PATH = "cheq_draft.jpeg"

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Couldn't load {IMAGE_PATH}")

print("Running OCR...")
chunks = run_ocr(image)

print("\n--- Raw OCR chunks ---")
for c in chunks:
    print(f"  '{c['text']}'  (confidence: {c['confidence']:.2f})")

print("\n--- Extracted fields ---")
fields = extract_fields(chunks)
for key, value in fields.items():
    print(f"  {key}: {value}")