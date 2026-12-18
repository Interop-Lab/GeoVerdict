"""
GeoCLIP baseline evaluation on the selected dataset.
Outputs: results/geoclip_results.csv with per-image predictions and metrics.
"""

import csv
import math
import os
import time
from pathlib import Path

import pandas as pd
from geoclip import GeoCLIP

BASE_DIR = Path(__file__).parent / "selected"
DATA_CSV = BASE_DIR / "data.csv"
OUT_DIR = Path(__file__).parent / "results"
OUT_CSV = OUT_DIR / "geoclip_results.csv"

OUT_DIR.mkdir(exist_ok=True)

THRESHOLDS = [1, 25, 200, 750, 2500]


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two (lat, lon) points."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def main():
    df = pd.read_csv(DATA_CSV)
    print(f"Dataset: {len(df)} images")

    print("Loading GeoCLIP model...")
    model = GeoCLIP()
    print("Model ready.\n")

    fieldnames = [
        "image_filename",
        "true_lat", "true_lon",
        "pred_lat", "pred_lon",
        "distance_km",
        *[f"acc@{t}km" for t in THRESHOLDS],
        "time_s",
        "error",
    ]

    # resume support: skip successfully-processed rows (re-try errors)
    done = set()
    if OUT_CSV.exists():
        with open(OUT_CSV, newline="", encoding="utf-8") as f:
            done = {row["image_filename"] for row in csv.DictReader(f) if not row.get("error")}
        print(f"Resuming: {len(done)} already done, {len(df) - len(done)} remaining.\n")

    mode = "a" if done else "w"
    with open(OUT_CSV, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not done:
            writer.writeheader()

        for i, row in df.iterrows():
            fname = row["image_filename"]
            if fname in done:
                continue

            img_path = BASE_DIR / fname
            true_lat, true_lon = float(row["latitude"]), float(row["longitude"])

            result = {"image_filename": fname, "true_lat": true_lat, "true_lon": true_lon}

            t0 = time.time()
            try:
                top_pred, _ = model.predict(str(img_path), top_k=1)
                pred_lat = float(top_pred[0][0])
                pred_lon = float(top_pred[0][1])
                dist = haversine(true_lat, true_lon, pred_lat, pred_lon)

                result.update({
                    "pred_lat": round(pred_lat, 6),
                    "pred_lon": round(pred_lon, 6),
                    "distance_km": round(dist, 3),
                    **{f"acc@{t}km": int(dist <= t) for t in THRESHOLDS},
                    "time_s": round(time.time() - t0, 2),
                    "error": "",
                })
            except Exception as e:
                result.update({
                    "pred_lat": "", "pred_lon": "", "distance_km": "",
                    **{f"acc@{t}km": "" for t in THRESHOLDS},
                    "time_s": round(time.time() - t0, 2),
                    "error": str(e),
                })

            writer.writerow(result)
            f.flush()

            n_done = i + 1
            if n_done % 10 == 0 or n_done == len(df):
                print(f"[{n_done}/{len(df)}] {fname}  dist={result.get('distance_km', 'ERR')} km")

    res = pd.read_csv(OUT_CSV)
    valid = res[res["distance_km"].notna() & (res["distance_km"] != "")]
    print(f"\n{'='*50}")
    print(f"GeoCLIP results  ({len(valid)}/{len(res)} valid)")
    print(f"Median distance : {valid['distance_km'].astype(float).median():.1f} km")
    for t in THRESHOLDS:
        col = f"acc@{t}km"
        acc = valid[col].astype(float).mean() * 100
        print(f"  Acc@{t:>4}km : {acc:.1f}%")
    print(f"{'='*50}")
    print(f"Saved to {OUT_CSV}")


if __name__ == "__main__":
    main()
