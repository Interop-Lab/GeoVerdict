# -*- coding: utf-8 -*-
"""
Download and privacy-blur the GeoVerdict-Bench images.

Pipeline:
  1. Serially download the images pointed to by the url column of
     GeoVerdict-Bench.csv, with a 2-second delay between each request.
  2. After each download (kept in memory only), perform privacy blurring.
  3. Save ONLY the processed image to ./images/. The raw, unprocessed image
     is never written to disk.

The CSV remains the source of image identifiers and ground-truth coordinates
used by the analysis scripts.
"""

import csv
import os
import time
from pathlib import Path
import cv2
import numpy as np
import requests
from hyperlpr3 import LicensePlateCatcher

# Anchor paths to this script's location (benchmark/) so the script works
# regardless of the caller's current working directory.
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "GeoVerdict-Bench.csv"
OUT_DIR = BASE_DIR / "images"
DELAY = 2                  # seconds between each download
TIMEOUT = 30
RETRIES = 3
JPEG_QUALITY = 95
BLUR_KSIZE = (51, 51)
LP_CONF_THRESHOLD = 0.5
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (60, 60)

def blur_region(img, x1, y1, x2, y2):
    """Gaussian-blur the region img[y1:y2, x1:x2] in place."""
    H, W = img.shape[:2]
    x1 = max(0, min(int(x1), W))
    x2 = max(0, min(int(x2), W))
    y1 = max(0, min(int(y1), H))
    y2 = max(0, min(int(y2), H))
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, BLUR_KSIZE, 0)

def detect_and_blur_faces(img, face_cascade, profile_cascade, gray=None):
    if gray is None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

    count = 0
    seen = []  # boxes already blurred, used for de-duplication

    def already_seen(b):
        bx, by, bw, bh = b
        for sx, sy, sw, sh in seen:
            # treat as duplicate if the center falls inside an existing box
            if sx <= bx + bw / 2 <= sx + sw and sy <= by + bh / 2 <= sy + sh:
                return True
        return False

    for cascade in (face_cascade, profile_cascade):
        flips = (False, True) if cascade is profile_cascade else (False,)
        for flip in flips:
            g = gray if not flip else cv2.flip(gray, 1)
            boxes = cascade.detectMultiScale(
                g, scaleFactor=FACE_SCALE_FACTOR,
                minNeighbors=FACE_MIN_NEIGHBORS, minSize=FACE_MIN_SIZE,
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(boxes) == 0:
                continue
            for (x, y, w, h) in boxes:
                if flip:
                    x = gray.shape[1] - x - w  # map back to original coords
                box = (x, y, w, h)
                if already_seen(box):
                    continue
                seen.append(box)
                # slightly enlarge the box to cover the whole face
                pad_x = int(w * 0.10)
                pad_y = int(h * 0.15)
                blur_region(img,
                            x - pad_x, y - pad_y,
                            x + w + pad_x, y + h + pad_y)
                count += 1
    return count

def detect_and_blur_plates(img, lp_catcher):
    results = lp_catcher(img)
    count = 0
    for item in results:
        if len(item) < 4:
            continue
        try:
            conf = float(item[1])
        except (TypeError, ValueError):
            continue
        if conf < LP_CONF_THRESHOLD:
            continue
        try:
            box = item[3]
            x1, y1, x2, y2 = [int(v) for v in box]
        except (TypeError, ValueError, IndexError):
            continue
        width = x2 - x1
        if width <= 0:
            continue
        mid_x = x1 + width // 2
        pad_y = int((y2 - y1) * 0.15)
        blur_region(img, mid_x, y1 - pad_y, x2, y2 + pad_y)
        count += 1
    return count

def download_to_memory(url, session):
    for attempt in range(1, RETRIES + 1):
        try:
            resp = session.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            return resp.content
        except Exception:
            if attempt < RETRIES:
                time.sleep(2)
    return None


def process_bytes(content, face_cascade, profile_cascade, lp_catcher):
    arr = np.frombuffer(content, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None, 0, 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    n_faces = detect_and_blur_faces(img, face_cascade, profile_cascade, gray)
    n_plates = detect_and_blur_plates(img, lp_catcher)
    return img, n_faces, n_plates


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Read the CSV
    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("url", "").strip()]
    total = len(rows)
    print(f"{total} URLs to download, save processed images to {OUT_DIR}/, "
          f"delay {DELAY}s")

    # Initialize detectors
    haar_dir = cv2.data.haarcascades
    face_cascade = cv2.CascadeClassifier(
        os.path.join(haar_dir, "haarcascade_frontalface_default.xml"))
    profile_cascade = cv2.CascadeClassifier(
        os.path.join(haar_dir, "haarcascade_profileface.xml"))
    if face_cascade.empty() or profile_cascade.empty():
        raise RuntimeError("Failed to load Haar face cascade models")
    lp_catcher = LicensePlateCatcher()

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/124.0 Safari/537.36"
    })

    ok = 0
    skip = 0
    fail = 0
    sum_faces = 0
    sum_plates = 0

    for i, row in enumerate(rows, 1):
        url = row["url"].strip()
        name = url.rsplit("/", 1)[-1]
        dst = os.path.join(OUT_DIR, name)

        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"[{i}/{total}] already exists, skip: {name}")
            skip += 1
            continue

        content = download_to_memory(url, session)
        if content is None:
            print(f"[{i}/{total}] download failed: {name}")
            fail += 1
            if i < total:
                time.sleep(DELAY)
            continue

        img, n_faces, n_plates = process_bytes(
            content, face_cascade, profile_cascade, lp_catcher)
        if img is None:
            print(f"[{i}/{total}] decode failed: {name}")
            fail += 1
            if i < total:
                time.sleep(DELAY)
            continue

        ext = os.path.splitext(name)[1].lower()
        if ext in (".jpg", ".jpeg"):
            params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        elif ext == ".png":
            params = [int(cv2.IMWRITE_PNG_COMPRESSION), 6]
        else:
            params = []
        ok_write, buf = cv2.imencode(ext if ext else ".jpg", img, params)
        if not ok_write:
            print(f"[{i}/{total}] encode failed: {name}")
            fail += 1
            if i < total:
                time.sleep(DELAY)
            continue
        data = buf.tobytes()
        tmp = dst + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dst)

        ok += 1
        sum_faces += n_faces
        sum_plates += n_plates
        tag = []
        if n_faces:
            tag.append(f"face={n_faces}")
        if n_plates:
            tag.append(f"plate={n_plates}")
        print(f"[{i}/{total}] OK {' '.join(tag) if tag else 'no detection'}: {name}")

        if i < total:
            time.sleep(DELAY)

    print("\n=== Done ===")
    print(f"downloaded and processed: {ok}")
    print(f"skipped (already exist): {skip}")
    print(f"failed: {fail}")
    print(f"total faces blurred: {sum_faces}")
    print(f"total plates (right half) blurred: {sum_plates}")
    print(f"total: {total}")


if __name__ == "__main__":
    main()
