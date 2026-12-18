"""Image encoding helpers for model requests and local artifacts."""

import io
import os
import base64
from typing import Tuple

from PIL import Image

from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)

# Raw-byte budget before converting an image to a base64 data URI.
MAX_DATA_URI_DECODED_BYTES = int(
    os.environ.get("OSINT_MAX_IMAGE_BYTES", str(3 * 1024 * 1024))
)
# Upper bound for the longest side before request-time encoding.
MAX_IMAGE_LONGEST_SIDE = int(
    os.environ.get("OSINT_MAX_IMAGE_LONGEST_SIDE", "4096")
)


def encode_image_to_base64(image_path: str) -> str:
    """Return the image file encoded as a base64 string."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception as e:
        logger.error(f"Image encoding failed: {e}")
        raise


def get_image_mime_type(image_path: str) -> str:
    """Infer an image MIME type from the filename extension."""
    ext = os.path.splitext(image_path)[1].lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
    }
    return mime_types.get(ext, "image/jpeg")


def _rgb_with_alpha_composite(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in getattr(img, "info", {})
    ):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
        return bg
    return img.convert("RGB")


def _jpeg_bytes_under_limit(
    image_path: str, max_bytes: int = MAX_DATA_URI_DECODED_BYTES
) -> Tuple[bytes, str]:
    """Re-encode an image as JPEG so its raw bytes fit the request budget."""
    with Image.open(image_path) as img:
        img = _rgb_with_alpha_composite(img)
        longest = max(img.size)
        scale = 1.0
        if longest > MAX_IMAGE_LONGEST_SIDE:
            scale = MAX_IMAGE_LONGEST_SIDE / longest
        # Degrade quality before reducing resolution.
        qualities = (95, 92, 88, 82, 75, 68, 60, 52, 44, 36, 28, 20)

        while scale >= 0.125:
            w = max(1, int(img.size[0] * scale))
            h = max(1, int(img.size[1] * scale))
            resized = img if scale >= 1.0 else img.resize((w, h), Image.LANCZOS)
            for q in qualities:
                buf = io.BytesIO()
                resized.save(buf, format="JPEG", quality=q, optimize=True)
                raw = buf.getvalue()
                if len(raw) <= max_bytes:
                    if q <= 75 or scale < 1.0:
                        logger.warning(
                            "[Locator] Image compressed to fit API size limit: %s "
                            "(q=%s, scale=%.3f, %d bytes)",
                            image_path, q, scale, len(raw),
                        )
                    return raw, "image/jpeg"
            scale *= 0.75

        buf = io.BytesIO()
        tiny = img.resize(
            (max(1, img.size[0] // 16), max(1, img.size[1] // 16)),
            Image.LANCZOS,
        )
        tiny.save(buf, format="JPEG", quality=15, optimize=True)
        raw = buf.getvalue()
        if len(raw) > max_bytes:
            raise ValueError(
                f"Could not encode image within {max_bytes} bytes: {image_path!r}"
            )
        logger.warning(
            "[Locator] Image was heavily compressed to fit API size limit: %s",
            image_path,
        )
        return raw, "image/jpeg"


def prepare_image_for_locator(image_path: str) -> str:
    """Prepare an image data URL for geolocation agent requests."""
    try:
        if not os.path.isfile(image_path):
            return image_path

        mime_type = get_image_mime_type(image_path)
        file_size = os.path.getsize(image_path)

        if file_size <= MAX_DATA_URI_DECODED_BYTES and mime_type == "image/jpeg":
            base64_image = encode_image_to_base64(image_path)
            return f"data:{mime_type};base64,{base64_image}"

        if file_size <= MAX_DATA_URI_DECODED_BYTES and mime_type in (
            "image/png",
            "image/webp",
            "image/gif",
            "image/bmp",
        ):
            # File size is the decoded byte size before base64 expansion.
            base64_image = encode_image_to_base64(image_path)
            return f"data:{mime_type};base64,{base64_image}"

        raw, out_mime = _jpeg_bytes_under_limit(image_path)
        b64 = base64.b64encode(raw).decode("utf-8")
        return f"data:{out_mime};base64,{b64}"
    except Exception as e:
        logger.error(f"[Locator] Image encoding failed: {e}")
        return image_path
