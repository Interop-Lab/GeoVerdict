import asyncio
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import torch

from PicImageSearch import BaiDu, Bing, GoogleLens, Network, Yandex



async def _search_with_local_file_async_yandex(image_path: str) -> List[Dict[str, Any]]:
    """Use Yandex image search for a local image file (highly robust OSINT source)."""
    async with Network() as client:
        yandex = Yandex(client=client)
        result = await yandex.search(file=image_path)
        out: List[Dict[str, Any]] = []
        if hasattr(result, "raw") and isinstance(result.raw, list):
            for item in result.raw:
                url = getattr(item, "url", None)
                if not url:
                    continue
                title = getattr(item, "title", "") or getattr(item, "source", "") or "Yandex match"
                out.append(
                    {
                        "title": title,
                        "url": url,
                        "thumbnail": getattr(item, "thumbnail", None),
                        "image_url": None,
                        "source": getattr(item, "source", "yandex"),
                        "kind": "yandex_item",
                    }
                )
        if not out and getattr(result, "url", None):
            out.append(
                {
                    "title": "Yandex visual search",
                    "url": result.url,
                    "thumbnail": None,
                    "image_url": None,
                    "source": "yandex",
                    "kind": "search_url",
                }
            )
        return out


async def _search_with_local_file_async_googlelens(image_path: str) -> List[Dict[str, Any]]:
    """Use Google Lens search for a local image file."""
    async with Network() as client:
        gl = GoogleLens(client=client)
        result = await gl.search(file=image_path)
        out: List[Dict[str, Any]] = []
        if hasattr(result, "raw") and isinstance(result.raw, list):
            for item in result.raw:
                url = getattr(item, "url", None)
                if not url:
                    continue
                out.append(
                    {
                        "title": getattr(item, "title", "") or "Google Lens match",
                        "url": url,
                        "thumbnail": getattr(item, "thumbnail", None),
                        "image_url": None,
                        "source": "google_lens",
                        "kind": "google_lens_item",
                    }
                )
        if not out and getattr(result, "url", None):
            out.append(
                {
                    "title": "Google Lens search",
                    "url": result.url,
                    "thumbnail": None,
                    "image_url": None,
                    "source": "google_lens",
                    "kind": "search_url",
                }
            )
        return out


async def _search_with_local_file_async_bing(image_path: str) -> Dict[str, Any]:
    """Use Bing visual search for a local image file (rich result)."""
    async with Network() as client:
        bing = Bing(client=client)
        result = await bing.search(file=image_path)
        return {
            "search_url": result.url,
            "best_guess": result.best_guess if result.best_guess else None,
            "pages_including": (
                [
                    {
                        "name": item.name,
                        "url": item.url,
                        "thumbnail": item.thumbnail,
                        "image_url": item.image_url,
                    }
                    for item in (result.pages_including or [])
                ]
            ),
            "visual_search": (
                [
                    {
                        "name": item.name,
                        "url": item.url,
                        "thumbnail": item.thumbnail,
                        "image_url": item.image_url,
                    }
                    for item in (result.visual_search or [])
                ]
            ),
            "related_searches": (
                [
                    {"text": item.text, "thumbnail": item.thumbnail}
                    for item in (result.related_searches or [])
                ]
            ),
            "travel": (
                {
                    "destination_name": (
                        result.travel.destination_name if result.travel else None
                    ),
                    "travel_guide_url": (
                        result.travel.travel_guide_url if result.travel else None
                    ),
                    "attractions": (
                        [
                            {
                                "title": attr.title,
                                "url": attr.url,
                                "search_url": attr.search_url,
                                "interest_types": attr.interest_types,
                            }
                            for attr in (result.travel.attractions or [])
                        ]
                        if result.travel
                        else []
                    ),
                    "travel_cards": (
                        [
                            {
                                "card_type": card.card_type,
                                "title": card.title,
                                "url": card.url,
                                "image_url": card.image_url,
                                "image_source_url": card.image_source_url,
                            }
                            for card in (result.travel.travel_cards or [])
                        ]
                        if result.travel
                        else []
                    ),
                }
                if result.travel
                else None
            ),
            "entities": (
                [
                    {
                        "name": entity.name,
                        "thumbnail": entity.thumbnail,
                        "description": entity.description,
                        "short_description": entity.short_description,
                        "profiles": entity.profiles if entity.profiles else [],
                    }
                    for entity in (result.entities or [])
                ]
            ),
        }


async def _search_with_local_file_async_baidu(image_path: str) -> List[Dict[str, Any]]:
    """Use Baidu image search for a local image file (exact matches list)."""
    async with Network() as client:
        baidu = BaiDu(client=client)
        result = await baidu.search(file=image_path)
        return [
            {"title": item.title, "url": item.url, "thumbnail": item.thumbnail}
            for item in (result.exact_matches or [])
        ]


def _normalize_baidu_result_to_list(
    baidu_raw: List[Dict[str, Any]], max_results: int = 12
) -> List[Dict[str, Any]]:
    """Convert Baidu results into a stable list schema: [{title,url,thumbnail,image_url,source,kind}]"""
    norm: List[Dict[str, Any]] = []
    for it in baidu_raw[: max_results if max_results > 0 else None]:
        if not isinstance(it, dict):
            continue
        norm.append(
            {
                "title": it.get("title", ""),
                "url": it.get("url"),
                "thumbnail": it.get("thumbnail"),
                "image_url": None,
                "source": "baidu",
                "kind": "exact_matches",
            }
        )
    return norm



def _normalize_bing_result_to_list(
    bing_result: Dict[str, Any], max_results: int = 12
) -> List[Dict[str, Any]]:
    """
    Convert Bing rich dict into a stable list schema:
      [{title,url,thumbnail,image_url,source,kind}]
    """
    out: List[Dict[str, Any]] = []

    best_guess = bing_result.get("best_guess")
    search_url = bing_result.get("search_url")
    if best_guess or search_url:
        out.append(
            {
                "title": best_guess or "Bing visual search",
                "url": search_url,
                "thumbnail": None,
                "image_url": None,
                "source": "bing",
                "kind": "best_guess" if best_guess else "search_url",
            }
        )

    def _ingest(items: Any, kind: str) -> None:
        if not isinstance(items, list):
            return
        for it in items:
            if not isinstance(it, dict):
                continue
            url = it.get("url")
            if not url:
                continue
            title = it.get("name") or it.get("title") or it.get("text") or ""
            out.append(
                {
                    "title": title,
                    "url": url,
                    "thumbnail": it.get("thumbnail"),
                    "image_url": it.get("image_url"),
                    "source": "bing",
                    "kind": kind,
                }
            )

    _ingest(bing_result.get("pages_including"), "pages_including")
    _ingest(bing_result.get("visual_search"), "visual_search")
    _ingest(bing_result.get("entities"), "entities")

    # De-dup by URL, preserve order
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for r in out:
        u = r.get("url")
        if not u or u in seen:
            continue
        seen.add(u)
        deduped.append(r)
        if max_results > 0 and len(deduped) >= max_results:
            break
    return deduped


async def _download_image_async(url: str, timeout: float = 3.0) -> Optional[bytes]:
    """Asynchronously download image bytes from a URL with a strict timeout."""
    if not url or not url.startswith(("http://", "https://")):
        return None
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            if resp.status_code == 200:
                return resp.content
    except Exception:
        pass
    return None


async def _rerank_results_lightglue_async(
    image_path: str,
    results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Rerank candidate search results using SIFT + DISK + LightGlue matching and RANSAC filtering.
    """
    if not results:
        return results

    try:
        import cv2
        import tempfile
        from lightglue import DISK, SIFT, LightGlue
        from lightglue.utils import load_image, rbd
    except ImportError as e:
        warnings.warn(f"LightGlue or OpenCV not installed or missing dependencies: {e}. Skipping reranking.")
        return results

    q_path = Path(image_path)
    if not q_path.exists():
        return results

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        # Load SIFT & DISK extractors and matchers
        sift_extractor = SIFT(max_num_keypoints=2048).eval().to(device)
        sift_matcher = LightGlue(features="sift").eval().to(device)

        disk_extractor = DISK(max_num_keypoints=2048).eval().to(device)
        disk_matcher = LightGlue(features="disk").eval().to(device)

        # Helper function to run feature extraction and matching
        def run_extractor_with_precomputed_q(q_feats, img_path1, extractor, matcher):
            with torch.no_grad():
                image1 = load_image(img_path1).to(device)
                feats1 = extractor.extract(image1)
                
                # Clone/copy the query features dict to avoid potential side effects
                q_feats_input = {k: v for k, v in q_feats.items()}
                
                matches01 = matcher({"image0": q_feats_input, "image1": feats1})
                q_feats_f, feats1_f, matches01 = [rbd(x) for x in [q_feats_input, feats1, matches01]]
                
                kpts0, kpts1 = q_feats_f["keypoints"], feats1_f["keypoints"]
                matches = matches01["matches"]
                scores = matches01["scores"]
                
                # Calculate fundamental matrix inliers
                inliers = []
                inlier_ratio = 0.0
                num_inliers = 0
                if len(matches) >= 8:
                    pts0 = kpts0[matches[:, 0]].cpu().numpy()
                    pts1 = kpts1[matches[:, 1]].cpu().numpy()
                    _, mask = cv2.findFundamentalMat(pts0, pts1, cv2.FM_RANSAC, 3.0)
                    if mask is not None:
                        inliers = (mask.ravel() == 1)
                        num_inliers = int(sum(inliers))
                        inlier_ratio = float(num_inliers / len(matches))
                        
                return {
                    "num_inliers": num_inliers,
                    "inlier_ratio": inlier_ratio,
                    "matches_len": len(matches)
                }

        def determine_match_local(sift_res, disk_res):
            sift_inliers = sift_res["num_inliers"]
            disk_inliers = disk_res["num_inliers"]
            
            sift_ratio = sift_res["inlier_ratio"]
            disk_ratio = disk_res["inlier_ratio"]
            
            min_inliers = min(sift_inliers, disk_inliers)
            combined_score = min_inliers * (sift_ratio + disk_ratio) / 2.0
            
            has_strong_match = (sift_inliers >= 20 or disk_inliers >= 20)
            has_mutual_agreement = (sift_inliers >= 8 and disk_inliers >= 8)
            has_good_ratio = (sift_ratio >= 0.20 and disk_ratio >= 0.20)
            
            is_match = has_strong_match and has_mutual_agreement and has_good_ratio
            return is_match, combined_score

        # Precompute features for the query image
        with torch.no_grad():
            q_image = load_image(str(q_path)).to(device)
            q_feats_sift = sift_extractor.extract(q_image)
            q_feats_disk = disk_extractor.extract(q_image)

        # Download candidate images in parallel
        dl_tasks = []
        indices = []
        for idx, res in enumerate(results):
            url = res.get("image_url") or res.get("thumbnail")
            if url:
                dl_tasks.append(_download_image_async(url))
                indices.append(idx)

        if dl_tasks:
            downloaded_data = await asyncio.gather(*dl_tasks)
        else:
            downloaded_data = []

        # Compare each downloaded candidate
        scored_items = []
        for bytes_data, orig_idx in zip(downloaded_data, indices):
            res_item = results[orig_idx]
            if not bytes_data:
                scored_items.append((False, 0.0, 0, res_item))
                continue

            tmp_path = None
            try:
                # Save downloaded image to a temp file
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp.write(bytes_data)
                    tmp_path = tmp.name

                # Run SIFT and DISK matching
                sift_res = run_extractor_with_precomputed_q(q_feats_sift, tmp_path, sift_extractor, sift_matcher)
                disk_res = run_extractor_with_precomputed_q(q_feats_disk, tmp_path, disk_extractor, disk_matcher)

                # Determine match
                is_match, combined_score = determine_match_local(sift_res, disk_res)

                # Populate ONLY the original compatibility fields:
                res_item["lightglue_matches"] = int(disk_res["num_inliers"])
                res_item["lightglue_score"] = float(combined_score)

                scored_items.append((is_match, combined_score, disk_res["num_inliers"], res_item))

            except Exception as e:
                warnings.warn(f"Failed to compare candidate {res_item.get('url')}: {e}")
                scored_items.append((False, 0.0, 0, res_item))
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        # Populate missing values for candidates that failed to download or process
        processed_res_items = {id(item) for _, _, _, item in scored_items}
        for res in results:
            if id(res) not in processed_res_items:
                res["lightglue_matches"] = 0
                res["lightglue_score"] = 0.0
                scored_items.append((False, 0.0, 0, res))

        # Sort scored_items descendingly by (is_match, combined_score, lightglue_matches)
        scored_items.sort(
            key=lambda x: (x[0], x[1], x[2]),
            reverse=True,
        )

        # Reconstruct sorted results
        results[:] = [item for _, _, _, item in scored_items]

    except Exception as e:
        warnings.warn(f"Error during LightGlue reranking: {e}")

    return results


async def _search_auto(
    image_path: str, *, max_results: int = 12, retries: int = 1
) -> List[Dict[str, Any]]:
    """
    Robust reverse image search:
    - Try Baidu first (highly robust, superb relevance).
    - Fallback to Yandex.
    - Fallback to Google Lens.
    - Fallback to Bing.
    """
    attempts: List[Dict[str, Any]] = []
    last_error: Optional[str] = None

    for attempt in range(max(1, retries + 1)):
        try:
            baidu_raw = await _search_with_local_file_async_baidu(image_path)
            baidu_list = _normalize_baidu_result_to_list(baidu_raw, max_results=max_results)
            if baidu_list:
                return baidu_list
            last_error = "baidu_empty"
            attempts.append({"provider": "baidu", "ok": True, "result": "empty"})
            break
        except Exception as e:
            last_error = f"baidu_error: {e}"
            attempts.append({"provider": "baidu", "ok": False, "error": str(e)})
            if attempt < retries:
                await asyncio.sleep(0.6 * (attempt + 1))
                continue

    try:
        yandex_list = await _search_with_local_file_async_yandex(image_path)
        if yandex_list:
            return yandex_list[: max_results if max_results > 0 else None]
        attempts.append({"provider": "yandex", "ok": True, "result": "empty"})
        last_error = (last_error + " | " if last_error else "") + "yandex_empty"
    except Exception as e:
        attempts.append({"provider": "yandex", "ok": False, "error": str(e)})
        last_error = (last_error + " | " if last_error else "") + f"yandex_error: {e}"

    try:
        gl_list = await _search_with_local_file_async_googlelens(image_path)
        if gl_list:
            return gl_list[: max_results if max_results > 0 else None]
        attempts.append({"provider": "google_lens", "ok": True, "result": "empty"})
        last_error = (last_error + " | " if last_error else "") + "google_lens_empty"
    except Exception as e:
        attempts.append({"provider": "google_lens", "ok": False, "error": str(e)})
        last_error = (last_error + " | " if last_error else "") + f"google_lens_error: {e}"

    try:
        bing_raw = await _search_with_local_file_async_bing(image_path)
        bing_list = _normalize_bing_result_to_list(
            bing_raw, max_results=max_results
        )
        if bing_list:
            return bing_list
        attempts.append({"provider": "bing", "ok": True, "result": "empty"})
    except Exception as e:
        attempts.append({"provider": "bing", "ok": False, "error": str(e)})

    if last_error:
        return [{"error": last_error, "attempts": attempts}]
    return [{"error": "no_results", "attempts": attempts}] if attempts else []



def reverse_image_search(
    image_path: str,
    *,
    provider: str = "auto",
    max_results: int = 12,
    retries: int = 1,
    rerank: bool = False,
) -> List[Dict[str, Any]]:
    """
    Sync wrapper used by LangChain tools.

    provider:
      - "auto" (default): Baidu -> Yandex -> Google Lens -> Bing fallback
      - "yandex": Yandex only
      - "googlelens": Google Lens only
      - "bing": Bing only
      - "baidu": Baidu only
    """
    if not Path(image_path).exists():
        raise FileNotFoundError(f"File does not exist: {image_path}")

    p = (provider or "auto").strip().lower()
    if p == "yandex":
        res = asyncio.run(_search_with_local_file_async_yandex(image_path))
        results = res[: max_results if max_results > 0 else None]
    elif p == "googlelens":
        res = asyncio.run(_search_with_local_file_async_googlelens(image_path))
        results = res[: max_results if max_results > 0 else None]
    elif p == "bing":
        raw = asyncio.run(_search_with_local_file_async_bing(image_path))
        results = _normalize_bing_result_to_list(raw, max_results=max_results)
    elif p == "baidu":
        raw = asyncio.run(_search_with_local_file_async_baidu(image_path))
        results = _normalize_baidu_result_to_list(raw, max_results=max_results)
    else:
        results = asyncio.run(_search_auto(image_path, max_results=max_results, retries=retries))

    # Apply LightGlue reranking if explicitly requested or via env var
    rerank_env = os.getenv("IMAGE_SEARCH_RERANK_LIGHTGLUE", "false").lower() in ("true", "1", "yes")
    if rerank or rerank_env:
        results = asyncio.run(_rerank_results_lightglue_async(image_path, results))

    return results


# Backwards-compatible name used elsewhere in the repo.
def search_with_local_file(image_path: str) -> List[Dict[str, Any]]:
    provider = os.getenv("IMAGE_SEARCH_PROVIDER", "auto")
    max_results = int(os.getenv("IMAGE_SEARCH_MAX_RESULTS", "12") or "12")
    retries = int(os.getenv("IMAGE_SEARCH_RETRIES", "1") or "1")
    rerank = os.getenv("IMAGE_SEARCH_RERANK_LIGHTGLUE", "false").lower() in ("true", "1", "yes")
    return reverse_image_search(
        image_path,
        provider=provider,
        max_results=max_results,
        retries=retries,
        rerank=rerank,
    )

