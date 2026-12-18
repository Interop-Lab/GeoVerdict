# osint_agents/tools/ocr_tools.py
import pytesseract
from PIL import Image as PILImage
import cv2
import os
import re


def preprocess_image_cv2(image_path: str):
    """Preprocess image cv2 helper."""
    img = cv2.imread(image_path)

    if img is None:
        return []

    results = []

    results.append(img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    results.append(gray)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    results.append(blur)

    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 21, 10
    )
    results.append(thresh)

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(otsu)

    return results


def clean_ocr_text(text: str) -> str:
    """Clean ocr text helper."""
    text = re.sub(r"\s+", " ", text)

    text = re.sub(
        r"[^0-9A-Za-z\u4e00-\u9fa5，。！？：:;“”\"\'\-\(\)\[\]\{\}\.\,/ ]", "", text
    )

    return text.strip()


def extract_text_from_image(image_path: str) -> str:
    """Extract text from image helper."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Specified image file not found: {image_path}")

    try:
        pil_img = PILImage.open(image_path)

        w, h = pil_img.size
        if max(w, h) < 800:
            pil_img = pil_img.resize((w * 2, h * 2), PILImage.LANCZOS)

        raw_results = []

        raw_results.append(pytesseract.image_to_string(pil_img, lang="chi_sim+eng"))

        preprocessed_imgs = preprocess_image_cv2(image_path)

        for img in preprocessed_imgs:
            pil_img2 = PILImage.fromarray(img)
            text = pytesseract.image_to_string(pil_img2, lang="chi_sim+eng")
            raw_results.append(text)

        combined = " ".join(raw_results)
        cleaned = clean_ocr_text(combined)

        return cleaned if cleaned else "No valid text recognized"

    except Exception as e:
        return f"OCR recognition failed: {str(e)}"
