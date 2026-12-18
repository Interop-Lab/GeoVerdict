"""Image enhancement helpers for small, blurry, or low-contrast crops."""

import os
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Dict, Any
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)


def enhance_image_super_resolution(
    image_path: str, scale_factor: int = 2, method: str = "lanczos"
) -> np.ndarray:
    """Enhance image super resolution helper."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image: {image_path}")

    h, w = img.shape[:2]
    new_h, new_w = h * scale_factor, w * scale_factor

    if method == "lanczos":
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
        enhanced = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    elif method == "cubic":
        enhanced = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    else:
        enhanced = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    return enhanced


def enhance_image_deblur(
    image_path: str, kernel_size: int = 5, strength: float = 1.0
) -> np.ndarray:
    """Enhance image deblur helper."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian = np.uint8(np.absolute(laplacian))

    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]]) * strength

    sharpened = cv2.filter2D(img, -1, kernel)

    gaussian = cv2.GaussianBlur(img, (0, 0), 2.0)
    unsharp = cv2.addWeighted(img, 1.0 + strength, gaussian, -strength, 0)

    enhanced = cv2.addWeighted(sharpened, 0.5, unsharp, 0.5, 0)

    return enhanced


def enhance_image_contrast_brightness(
    image_path: str, contrast: float = 1.2, brightness: float = 10
) -> np.ndarray:
    """Enhance image contrast brightness helper."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image: {image_path}")

    enhanced = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

    return enhanced


def enhance_image_denoise(image_path: str, method: str = "bilateral") -> np.ndarray:
    """Enhance image denoise helper."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image: {image_path}")

    if method == "bilateral":
        enhanced = cv2.bilateralFilter(img, 9, 75, 75)
    elif method == "gaussian":
        enhanced = cv2.GaussianBlur(img, (5, 5), 0)
    elif method == "nlm":
        enhanced = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    else:
        enhanced = img

    return enhanced


def enhance_image_comprehensive(
    image_path: str,
    output_path: Optional[str] = None,
    enhance_small: bool = True,
    enhance_blur: bool = True,
    enhance_contrast: bool = True,
    enhance_denoise: bool = True,
    scale_threshold: int = 800,
    scale_factor: int = 2,
) -> Dict[str, Any]:
    """Enhance image comprehensive helper."""
    try:
        if not os.path.exists(image_path):
            return {
                "success": False,
                "error": f"Image file does not exist: {image_path}",
                "original_path": image_path,
                "enhanced_path": None,
            }

        img = cv2.imread(image_path)
        if img is None:
            return {
                "success": False,
                "error": f"Unable to read image: {image_path}",
                "original_path": image_path,
                "enhanced_path": None,
            }

        original_h, original_w = img.shape[:2]
        original_size = (original_w, original_h)
        enhanced = img.copy()
        enhancements_applied = []

        max_dimension = max(original_w, original_h)
        is_small = max_dimension < scale_threshold

        if enhance_small and is_small:
            logger.info(
                f"Detected small image ({max_dimension}px < {scale_threshold}px); applying super-resolution upscaling"
            )
            enhanced = enhance_image_super_resolution(
                image_path, scale_factor=scale_factor, method="lanczos"
            )
            enhancements_applied.append(f"super-resolution upscaling ({scale_factor}x)")

        if enhance_denoise:
            logger.info("Applying denoising")
            enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
            enhancements_applied.append("denoising")

        if enhance_blur:
            logger.info("Applying deblurring and sharpening")
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]]) * 1.2
            sharpened = cv2.filter2D(enhanced, -1, kernel)

            gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
            unsharp = cv2.addWeighted(enhanced, 1.0 + 1.2, gaussian, -1.2, 0)

            enhanced = cv2.addWeighted(sharpened, 0.5, unsharp, 0.5, 0)
            enhancements_applied.append("deblurring and sharpening")

        if enhance_contrast:
            logger.info("Applying contrast and brightness enhancement")
            enhanced = cv2.convertScaleAbs(enhanced, alpha=1.15, beta=5)
            enhancements_applied.append("contrast and brightness enhancement")

        results_root = os.getenv("SAM_RESULT_PATH", "./results/image_caches")
        input_path = Path(image_path)
        image_id = os.path.splitext(os.path.basename(image_path))[0]

        def _under_results(p: str) -> bool:
            try:
                Path(p).resolve().relative_to(Path(results_root).resolve())
                return True
            except (ValueError, OSError):
                return False

        if output_path:
            if _under_results(output_path):
                final_output = output_path
            else:
                final_output = os.path.join(
                    results_root, image_id, os.path.basename(output_path)
                )
        else:
            if _under_results(str(input_path.parent)):
                final_output = str(
                    input_path.parent / f"{input_path.stem}_enhanced{input_path.suffix}"
                )
            else:
                final_output = os.path.join(
                    results_root, image_id, f"{input_path.stem}_enhanced{input_path.suffix}"
                )

        os.makedirs(os.path.dirname(final_output), exist_ok=True)
        output_path = final_output

        cv2.imwrite(output_path, enhanced)

        enhanced_h, enhanced_w = enhanced.shape[:2]
        enhanced_size = (enhanced_w, enhanced_h)

        logger.info(
            f"Image enhancement completed: {original_size} -> {enhanced_size}, "
            f"applied {len(enhancements_applied)} enhancement method(s)"
        )

        return {
            "success": True,
            "original_path": image_path,
            "enhanced_path": output_path,
            "original_size": original_size,
            "enhanced_size": enhanced_size,
            "enhancements_applied": enhancements_applied,
        }

    except Exception as e:
        logger.error(f"Image enhancement failed: {e}", exc_info=True)
        return {
            "success": False,
            "error": str(e),
            "original_path": image_path,
            "enhanced_path": None,
        }


def enhance_image(
    image_path: str, output_path: Optional[str] = None, mode: str = "auto"
) -> Dict[str, Any]:
    """Enhance image helper."""
    if mode == "auto":
        return enhance_image_comprehensive(
            image_path,
            output_path=output_path,
            enhance_small=True,
            enhance_blur=True,
            enhance_contrast=True,
            enhance_denoise=True,
        )
    elif mode == "small":
        return enhance_image_comprehensive(
            image_path,
            output_path=output_path,
            enhance_small=True,
            enhance_blur=False,
            enhance_contrast=False,
            enhance_denoise=False,
        )
    elif mode == "blur":
        return enhance_image_comprehensive(
            image_path,
            output_path=output_path,
            enhance_small=False,
            enhance_blur=True,
            enhance_contrast=False,
            enhance_denoise=True,
        )
    elif mode == "full":
        return enhance_image_comprehensive(
            image_path,
            output_path=output_path,
            enhance_small=True,
            enhance_blur=True,
            enhance_contrast=True,
            enhance_denoise=True,
        )
    else:
        return {
            "success": False,
            "error": f"Unknown enhancement mode: {mode}",
            "original_path": image_path,
            "enhanced_path": None,
        }
