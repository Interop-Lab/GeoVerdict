"""Download the fixed MAPBench-V2-100 transfer subset.

The script downloads only `test_metadata_v2.jsonl` from the ModelScope dataset
`yux1ang/MAPBench-V2`, samples 100 test entries with `random.Random(0)`, and
copies those images into `images/`. The companion CSV manifest remains the
source of ground-truth coordinates used by the analysis scripts.
"""

import json
import os
import random
import shutil
from pathlib import Path

from modelscope.hub.snapshot_download import snapshot_download

# Configuration.
DATASET_ID  = "yux1ang/MAPBench-V2"
SEED        = 0
N           = 100
OUT_IMAGES  = Path(__file__).parent / "images"

# Step 1: download only the metadata JSONL.
print("=" * 60)
print("Step 1  Downloading metadata file only ...")
print("=" * 60)

meta_cache = snapshot_download(
    DATASET_ID,
    repo_type="dataset",
    allow_patterns=["test_metadata_v2.jsonl"],
)
meta_path = Path(meta_cache) / "test_metadata_v2.jsonl"
print(f"  Metadata saved to: {meta_path}")

# Step 2: sample the fixed target filenames.
print()
print("=" * 60)
print(f"Step 2  Sampling {N} images with seed={SEED} ...")
print("=" * 60)

with open(meta_path, encoding="utf-8") as f:
    all_entries = [json.loads(line) for line in f if line.strip()]

print(f"  Total test entries: {len(all_entries)}")

rng = random.Random(SEED)
sampled = rng.sample(all_entries, N)

# Target filenames only, without the dataset path prefix.
target_filenames = {Path(e["image"]).name for e in sampled}

print(f"  Selected {len(target_filenames)} unique filenames")
print(f"  First 5: {sorted(target_filenames)[:5]}")

# Step 3: download the selected images.
print()
print("=" * 60)
print("Step 3  Downloading 100 images ...")
print("=" * 60)

# Match only the selected images.
allow_patterns = [f"images/{fn}" for fn in target_filenames]

images_cache = snapshot_download(
    DATASET_ID,
    repo_type="dataset",
    allow_patterns=allow_patterns,
)

# Copy images from the ModelScope cache into the local images directory.
OUT_IMAGES.mkdir(parents=True, exist_ok=True)
copied, missing = 0, []
for fn in target_filenames:
    src = Path(images_cache) / "images" / fn
    dst = OUT_IMAGES / fn
    if src.exists():
        shutil.copy2(src, dst)
        copied += 1
    else:
        missing.append(fn)

print(f"  Copied : {copied}")
print(f"  Missing: {len(missing)}")
if missing:
    print("  Missing files:", missing)

# Done.
print()
print("=" * 60)
print(f"Done. {copied} images saved to '{OUT_IMAGES}/'")
print("=" * 60)
