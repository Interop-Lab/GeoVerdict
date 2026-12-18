try:
    from imagedl import imagedl
except ImportError:
    imagedl = None

from typing import Union, List

results_by_query = {}
base_download_dir = "./imagedl_downloads"


def extract_image_info_unified(info: dict) -> dict:
    raw = info.get("raw_data") or {}

    title = raw.get("fromPageTitleEnc") or raw.get("title") or raw.get("fromPageTitle")

    url = info.get("identifier")
    if not isinstance(url, str) or not url.startswith("http"):
        url = raw.get("image")

    if not isinstance(url, str):
        candidates = info.get("candidate_urls")
        if isinstance(candidates, list):
            url = next((u for u in candidates if isinstance(u, str)), None)

    return {
        "title": title,
        "url": url,
    }


async def search_images_with_imagedl(query: Union[str, List[str]], limits: int = 30):
    """Search images with imagedl helper."""
    is_single_query = isinstance(query, str)
    queries = [query] if is_single_query else query
    if not queries:
        return None if is_single_query else {}

    for q in queries:
        if imagedl is None:
            print(f"Warning: imagedl module not found. Skipping search for: {q}")
            results_by_query[q] = None
            continue
        try:
            image_client = imagedl.ImageClient(
                # image_source="BingImageClient",
                image_source="BaiduImageClient",
                search_limits=limits,
                num_threadings=10,
                init_image_client_cfg={
                    "max_retries": 5,
                    "work_dir": base_download_dir,
                },
                request_overrides={
                    "timeout": 10,
                },
            )
            image_infos = image_client.search(
                q, search_limits_overrides=limits, num_threadings_overrides=10
            )
            results_by_query[q] = [
                extract_image_info_unified(info) for info in image_infos[:10]
            ]

        except Exception as e:
            import traceback

            traceback.print_exc()
            results_by_query[q] = None

    if is_single_query:
        return results_by_query.get(query, None)
    else:
        return results_by_query
