"""Image similarity helpers using DINOv2 feature embeddings and LPIPS distances."""

import os
from typing import List, Dict, Union
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
import torch
from dotenv import load_dotenv
from torchvision import transforms
import requests

load_dotenv()

models_dir = os.getenv("TORCH_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "torch")
os.environ["TORCH_HOME"] = models_dir

try:
    from transformers import AutoImageProcessor, AutoModel

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers is not installed; DINOv2 is unavailable")
    print("install: pip install transformers")

try:
    import lpips

    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("Warning: lpips is not installed; LPIPS is unavailable")
    print("install: pip install lpips")


def _is_url(path: str) -> bool:
    """Is url helper."""
    return path.startswith("http://") or path.startswith("https://")


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}


def _load_image_from_source(path_or_url: str) -> Image.Image:
    if path_or_url.startswith(("http://", "https://")):
        resp = requests.get(
            path_or_url,
            headers=HEADERS,
            timeout=10,
            stream=True,
        )
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    else:
        return Image.open(path_or_url).convert("RGB")


def load_dinov2_model(
    model_name: str = "facebook/dinov2-base",
    local_files_only: bool = True,
):
    """Load dinov2 model helper."""
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers not installed，install: pip install transformers")

    try:
        processor = AutoImageProcessor.from_pretrained(
            model_name,
            cache_dir=models_dir,
            local_files_only=True,
        )
        model = AutoModel.from_pretrained(
            model_name,
            cache_dir=models_dir,
            local_files_only=True,
        )

    except Exception:

        processor = AutoImageProcessor.from_pretrained(
            model_name,
            cache_dir=models_dir,
            local_files_only=False,
        )
        model = AutoModel.from_pretrained(
            model_name,
            cache_dir=models_dir,
            local_files_only=False,
        )

    model.eval()

    model = model.to(target_device)

    print(f"[OK] DINOv2 model loaded on {device.upper()}")

    return model, processor


def load_lpips_model(
    net: str = "alex",
    local_files_only: bool = True,
):
    """Load lpips model helper."""
    if not LPIPS_AVAILABLE:
        raise ImportError("lpips not installed，install: pip install lpips")

    try:
        model = lpips.LPIPS(net=net, verbose=False)
        model.eval()
        model = model.to(device)
        print(f"[OK] LPIPS model loaded on {device.upper()}")
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load LPIPS model: {e}")


device = "cuda" if torch.cuda.is_available() else "cpu"
target_device = torch.device(device)
dinov2_model = None
dinov2_processor = None
lpips_model = None


def _ensure_models():
    """Ensure models helper."""
    global dinov2_model, dinov2_processor, lpips_model
    if dinov2_model is None or lpips_model is None:
        from osint_agents.utils.cuda_load_lock import cuda_load_lock
        with cuda_load_lock():
            if dinov2_model is None:
                dinov2_model, dinov2_processor = load_dinov2_model(
                    model_name="facebook/dinov2-base", local_files_only=True
                )
            if lpips_model is None:
                lpips_model = load_lpips_model(net="alex", local_files_only=True)


def encode_image_dinov2(
    image_path: str,
    model,
    processor,
) -> np.ndarray:
    """Encode image dinov2 helper."""
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            features = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        return features[0]

    except Exception as e:
        print(f"Failed to encode image {image_path}: {e}")
        import traceback

        traceback.print_exc()
        try:
            feature_dim = model.config.hidden_size
        except:
            feature_dim = 768
        return np.zeros(feature_dim)


def encode_images_batch_dinov2(
    image_paths: List[str],
    model,
    processor,
    batch_size: int = 8,
) -> np.ndarray:
    """Encode images batch dinov2 helper."""
    all_features = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        batch_images = []

        for img_path in batch_paths:
            try:
                image = _load_image_from_source(img_path)
                batch_images.append(image)
            except Exception as e:
                print(f"Failed to load web image {img_path}: {e}")
                batch_images.append(Image.new("RGB", (224, 224), (0, 0, 0)))

        try:
            inputs = processor(images=batch_images, return_tensors="pt")
            inputs = {k: v.to(target_device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                features = outputs.last_hidden_state[:, 0, :].cpu().numpy()

            all_features.append(features)

        except Exception as e:
            print(f"Batch encoding failed: {e}")
            import traceback

            traceback.print_exc()
            try:
                feature_dim = model.config.hidden_size
            except:
                feature_dim = 768
            all_features.append(np.zeros((len(batch_images), feature_dim)))

    if all_features:
        return np.vstack(all_features)
    else:
        try:
            feature_dim = model.config.hidden_size
        except:
            feature_dim = 768
        return np.zeros((0, feature_dim))


def lpips_dinov2_batch_similarity_analysis(
    base_image_path: str,
    test_image_paths: Union[List[str], str],
    threshold: float = 0.5,
) -> Dict:
    """Lpips dinov2 batch similarity analysis helper."""
    from osint_agents.utils.inference_client import is_rpc_enabled, rpc_call
    if is_rpc_enabled():
        return rpc_call("/similarity", {
            "base_image_path": base_image_path,
            "test_image_paths": test_image_paths,
            "threshold": threshold,
        })
    _ensure_models()

    if not os.path.exists(base_image_path):
        raise FileNotFoundError(f"Base image does not exist: {base_image_path}")

    if isinstance(test_image_paths, str):
        path = Path(test_image_paths)
        if path.is_dir():
            image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
            test_images = [
                str(p) for p in path.iterdir() if p.suffix.lower() in image_extensions
            ]
        elif path.is_file():
            test_images = [test_image_paths]
        else:
            test_images = [test_image_paths]
    elif isinstance(test_image_paths, list):
        test_images = test_image_paths
    else:
        raise TypeError(
            f"test_image_paths must be a string or list; current type: {type(test_image_paths)}"
        )

    if not test_images:
        return {
            "overall_score": 0.0,
        }

    base_dinov2_feat = None
    base_lpips_img = None

    test_dinov2_feats = None
    base_dinov2_feat = encode_image_dinov2(
        base_image_path, dinov2_model, dinov2_processor
    )
    test_dinov2_feats = encode_images_batch_dinov2(
        test_images,
        dinov2_model,
        dinov2_processor,
        batch_size=8,
    )

    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    try:
        base_img = Image.open(base_image_path).convert("RGB")
        base_lpips_img = transform(base_img).unsqueeze(0)
        if device == "cuda":
            base_lpips_img = base_lpips_img.cuda()
    except Exception as e:
        print(f"Failed to load base image for LPIPS: {e}")
        base_lpips_img = None

    all_results = []
    similar_images = []

    for i, test_img_path in enumerate(test_images):

        if (not _is_url(test_img_path)) and (not os.path.exists(test_img_path)):
            all_results.append(
                {
                    "image_path": test_img_path,
                    "lpips_distance": None,
                    "dinov2_similarity": None,
                    "combined_score": None,
                    "is_similar": False,
                    "error": f"File does not exist: {test_img_path}",
                }
            )
            continue

        result = {"image_path": test_img_path}

        if base_lpips_img is not None:
            try:
                test_img = _load_image_from_source(test_img_path)
                test_lpips_img = transform(test_img).unsqueeze(0)
                if device == "cuda":
                    test_lpips_img = test_lpips_img.cuda()

                with torch.no_grad():
                    lpips_dist = lpips_model(base_lpips_img, test_lpips_img)
                    lpips_dist = float(lpips_dist.item())

                result["lpips_distance"] = lpips_dist
                lpips_similarity = 1.0 / (1.0 + lpips_dist)
                result["lpips_similarity"] = lpips_similarity

            except Exception as e:
                result["lpips_distance"] = float("inf")
                result["lpips_similarity"] = 0.0
                result["lpips_error"] = str(e)
        else:
            result["lpips_distance"] = float("inf")
            result["lpips_similarity"] = 0.0
            result["lpips_error"] = "Base image loading failed"

        try:
            test_dinov2_feat = test_dinov2_feats[i]

            feat1_norm = base_dinov2_feat / (np.linalg.norm(base_dinov2_feat) + 1e-8)
            feat2_norm = test_dinov2_feat / (np.linalg.norm(test_dinov2_feat) + 1e-8)
            dinov2_sim = np.dot(feat1_norm, feat2_norm)
            dinov2_sim = (dinov2_sim + 1) / 2

            result["dinov2_similarity"] = float(dinov2_sim)

        except Exception as e:
            result["dinov2_similarity"] = 0.0
            result["dinov2_error"] = str(e)

        lpips_sim = result.get("lpips_similarity", 0.0)
        dinov2_sim = result.get("dinov2_similarity", 0.0)
        combined_score = (lpips_sim + dinov2_sim) / 2.0
        result["combined_score"] = combined_score
        final_score = combined_score

        result["final_score"] = final_score
        result["is_similar"] = final_score >= threshold

        if result["is_similar"]:
            similar_images.append(
                {
                    "image_path": test_img_path,
                    "score": final_score,
                    "lpips_distance": result.get("lpips_distance"),
                    "lpips_similarity": result.get("lpips_similarity"),
                    "dinov2_similarity": result.get("dinov2_similarity"),
                    "combined_score": result.get("combined_score"),
                }
            )

        all_results.append(result)

    total_images = len(test_images)
    similar_count = len(similar_images)
    similar_ratio = similar_count / total_images if total_images > 0 else 0.0

    all_scores = [
        r["final_score"] for r in all_results if r.get("final_score") is not None
    ]
    overall_score = sum(all_scores) / len(all_scores) if all_scores else 0.0

    return {
        "overall_score": round(overall_score, 4),
    }
