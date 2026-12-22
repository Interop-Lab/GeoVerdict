# GeoVerdict: Image Geolocalization as Dynamic Evidential Argumentation with Vision-Language Agents

**GeoVerdict · AAAI 2027**

📑 [Paper](https://arxiv.org/pdf/2612.26261) &nbsp; | &nbsp; 🚀 [Quick start](#quick-start) &nbsp; | &nbsp; 🌍 [GeoVerdict-Bench](benchmark/) &nbsp; | &nbsp; 📖 [Citation](#citation)

[![GeoVerdict inspects local image regions, weighs conflicting clues in a Cognitive State Graph, and narrows the location to a site in Shanghai.](assets/overview.png)](assets/overview.pdf)

## Abstract

Image geolocalization, inferring where a photograph was taken from its visual content alone, underpins news verification, open-source intelligence, and disaster response. The task is hardest on scenes with no landmark, where the answer must be assembled from small, scattered, and partly conflicting clues. Vision-language models (VLMs) process such scenes in a single inference pass: tiny clues go unnoticed, conflicts are never explicitly weighed, and an early wrong guess steers all later output.

We propose **GeoVerdict**, a training-free framework that instead treats geolocalization as *dynamic evidential argumentation*: observations extracted from magnified image regions serve as arguments that support or refute candidate locations and are ranked against one another when they clash. A location becomes the verdict only by surviving adjudication against every recorded counter-argument. A Cognitive State Graph records the arguments and their relations, and deterministic graph diagnostics route each *open issue* that still blocks a verdict to the VLM agent equipped to resolve it.

We further release **GeoVerdict-Bench**, a leakage-controlled benchmark of 400 landmark-free images with conflicting clues. On it, GeoVerdict lifts the 1-km accuracy of an open-source backbone from 0.5% to 5.8%, an 11.5× gain and 3.2× the accuracy of the strongest dedicated geolocalization baseline, and reaches 9.8% with a stronger proprietary backbone; it also reduces geodesic error on 78.5% of the images relative to direct prompting of the same backbone.

## Quick start

### 1. Install the dependencies

Use Python 3.11.7. Run these commands from the repository root for CUDA 12.1.

```bash
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

### 2. Download the models

- **YOLO** — Save [yolo26n-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) in [`models/`](models/), or set `YOLO_MODEL_PATH` to an existing checkpoint.
- **CLIP ViT-L/14** — GeoCLIP downloads [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) on first use. To cache it in `models/` ahead of time, run the following from the repository root.

```bash
export HF_HUB_CACHE="$PWD/models"
hf download openai/clip-vit-large-patch14 --include "*.json" "merges.txt" "model.safetensors"
```

Use the same shell for inference, or repeat the `export` command in each new shell.

### 3. Configure the API

Create `.env` in the repository root using the settings in [`.env.example`](.env.example). Replace the two placeholders with your provider’s endpoint and API key.

```dotenv
OPENAI_BASE_URL=<your-provider-base-url>
OPENAI_API_KEY=<your-api-key>
OPENAI_MODEL_NAME=qwen3.6-35b-a3b

TORCH_HOME=./models
YOLO_MODEL_PATH=./models/yolo26n-seg.pt
```

### 4. Geolocate an image

```bash
python main.py ./example/01.png --output demo.json
```

This command runs the [sample image](example/01.png) and saves the prediction to `demo.json`. To test your own photo, replace `./example/01.png` with its path.

## Benchmarks

| Dataset | Images | Purpose | Manifest |
| --- | ---: | --- | --- |
| **GeoVerdict-Bench** | 400 | Landmark-free scenes across 29 province-level regions in China, selected for conflicting visual clues | [CSV](benchmark/GeoVerdict-Bench/GeoVerdict-Bench.csv) |
| **MAPBench-V2-100** | 100 | Transfer evaluation on a fixed subset of the external MAPBench-V2 test split | [CSV](benchmark/MAPBench-V2-100/MAPBench-V2-100.csv) |

The repository distributes manifests and scripts. Images are retrieved from third-party sources. Install the extra dependency for each dataset you want to prepare.

```bash
# GeoVerdict-Bench
python -m pip install hyperlpr3
python benchmark/GeoVerdict-Bench/download_and_blur.py

# MAPBench-V2-100
python -m pip install modelscope
python benchmark/MAPBench-V2-100/download.py
```

Each script writes to an `images/` directory beside its manifest. Check the download summary and match the filenames against the manifest before scoring.

- **GeoVerdict-Bench** uses photographs contributed to [Tuxun](https://tuxun.fun). The script detects faces and license plates and applies blurring in memory. Source URLs point to original images. Review processed images for missed detections before sharing them.
- **MAPBench-V2-100** uses `random.Random(0).sample(entries, 100)` on the original 2,398 test entries. The order of the upstream metadata affects the sample. Use the committed CSV to verify the selected IDs and follow the original dataset terms.

For evaluation, pass only the image and an opaque ID to the model. Keep URLs, coordinates, and place names out of prompts. See the [benchmark guide](benchmark/README.md) for the file layout.

## Citation

If you use GeoVerdict or GeoVerdict-Bench in your research, please cite our [paper](https://arxiv.org/abs/2612.26261).

```bibtex
@misc{pan2026geoverdict,
  title         = {{GeoVerdict}: Image Geolocalization as Dynamic Evidential Argumentation with Vision-Language Agents},
  author        = {Pan, Hongling and Wang, Ruoxuan and Tong, Hao and Lin, Yuhui and
                   Zhao, Yuhang and Wu, Kaidong and Jing, Xiang and Zhang, Ying},
  year          = {2026},
  eprint        = {2612.26261},
  archivePrefix = {arXiv},
  primaryClass  = {cs.MA},
  url           = {https://arxiv.org/abs/2612.26261}
}
```
