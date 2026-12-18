# Benchmark Data Scripts

This directory stores dataset manifests and download/preprocessing helpers used
by the evaluation scripts in `analysis/`.

The Code and Data Supplement is limited to 50 MB, so the submission includes
image URLs, fixed manifests, and the download/preprocessing scripts rather than
bundling the image files themselves.
The links referenced by these manifests point to third-party external resources
that are not controlled by the authors; they are not links to an
author-controlled external code/data repository.

## GeoVerdict-Bench

- Manifest: `GeoVerdict-Bench/GeoVerdict-Bench.csv`
- Image script: `GeoVerdict-Bench/download_and_blur.py`
- Output: `GeoVerdict-Bench/images/`

The manifest is the source of the fixed GeoVerdict-Bench sample and its
ground-truth coordinates. The download script reads the manifest `url` column,
downloads each image serially, applies face/license-plate blurring in memory,
and writes only the processed image to `images/`.

## MAPBench-V2-100

- Manifest: `MAPBench-V2-100/MAPBench-V2-100.csv`
- Image script: `MAPBench-V2-100/download.py`
- Output: `MAPBench-V2-100/images/`

The MAPBench script downloads metadata from `yux1ang/MAPBench-V2`, applies the
fixed `random.Random(0)` sample of 100 test records, and copies only those
images into `images/`. The CSV manifest supplies the fixed transfer-set
ground truth used by `analysis/summarize_mapbench_predictions.py` and paired
significance tests.
