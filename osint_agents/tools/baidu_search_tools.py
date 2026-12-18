"""Baidu search helpers with python-baidusearch and official API fallback support."""

import os
import time
import threading
import requests
from typing import Dict, List, Optional
import json
from dotenv import load_dotenv
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)

load_dotenv()

_search_lock = threading.Lock()
_last_search_time = 0.0

_degradation_end_time = 0.0

try:
    from baidusearch.baidusearch import search as baidu_raw_search
    BAIDUSEARCH_AVAILABLE = True
except ImportError:
    BAIDUSEARCH_AVAILABLE = False
    logger.warning(
        "baidusearch package not installed. Install it with: pip install baidusearch"
    )


def _wait_rate_limit(query: str):
    global _last_search_time
    with _search_lock:
        now = time.time()
        elapsed = now - _last_search_time
        if elapsed < 1.0:
            sleep_time = 1.0 - elapsed
            logger.info(
                f"Baidu search rate limit: sleeping {sleep_time:.2f} seconds before searching '{query}'..."
            )
            time.sleep(sleep_time)
        _last_search_time = time.time()


def search_with_baidu_official(
    query: str,
    max_results: int = 5,
) -> Dict[str, any]:
    """Search with baidu official helper."""
    result = {
        "query": query,
        "results": [],
        "success": False,
        "error": None,
    }

    token = os.environ.get("BAIDU_APPBUILDER_TOKEN", os.environ.get("APPBUILDER_TOKEN", ""))
    if not token:
        error_msg = "Baidu Official Search API error: BAIDU_APPBUILDER_TOKEN or APPBUILDER_TOKEN is not configured in .env."
        result["error"] = error_msg
        logger.error(error_msg)
        return result

    url = "https://qianfan.baidubce.com/v2/ai_search/web_search"
    headers = {
        "X-Appbuilder-Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    payload = {
        "messages": [
            {
                "role": "user",
                "content": query
            }
        ],
        "search_source": "baidu_search_v2",
        "resource_type_filter": [{"type": "web", "top_k": max_results}]
    }

    try:
        logger.info(f"Querying Baidu Official Search API with query: '{query}'")
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        resp_data = response.json()

        if "code" in resp_data and resp_data["code"] != "0" and resp_data["code"] != 0:
            error_msg = f"Baidu Official Search API returned error: code={resp_data.get('code')}, message={resp_data.get('message')}"
            result["error"] = error_msg
            logger.error(error_msg)
            return result

        references = resp_data.get("references", [])
        for item in references:
            result_item = {
                "title": item.get("title", "").strip(),
                "url": item.get("url", "").strip(),
                "content": item.get("content", "").strip(),
            }
            result["results"].append(result_item)

        result["success"] = True
        logger.info(f"Baidu Official Search successful, found {len(result['results'])} results")
    except Exception as e:
        error_msg = f"Baidu Official Search API request exception: {str(e)}"
        result["error"] = error_msg
        logger.error(error_msg, exc_info=True)

    return result


def search_with_baidu(
    query: str,
    max_results: int = 5,
) -> Dict[str, any]:
    """Search with baidu helper."""
    global _degradation_end_time
    
    result = {
        "query": query,
        "results": [],
        "success": False,
        "error": None,
    }

    if not BAIDUSEARCH_AVAILABLE:
        result["error"] = (
            "baidusearch Python package not installed. Please install it with: pip install baidusearch"
        )
        return result

    now = time.time()
    is_degraded = False
    with _search_lock:
        if now < _degradation_end_time:
            is_degraded = True

    if is_degraded:
        remaining_degradation = _degradation_end_time - now
        logger.info(
            f"Baidu search is in 90s degradation period (remaining {remaining_degradation:.1f}s). "
            f"Routing query '{query}' directly to Baidu Official Search API."
        )
        _wait_rate_limit(query)
        return search_with_baidu_official(query, max_results=max_results)

    _wait_rate_limit(query)
    try:
        logger.info(
            f"Searching Baidu with baidusearch library (normal state) for query: '{query}'"
        )
        raw_results = baidu_raw_search(query, num_results=max_results)
    except Exception as e:
        raw_results = []
        logger.error(f"Baidu search library exception: {str(e)}", exc_info=True)

    if raw_results:
        for item in raw_results:
            result_item = {
                "title": item.get("title", "").strip(),
                "url": item.get("url", "").strip(),
                "content": item.get("abstract", "").strip(),
            }
            result["results"].append(result_item)

        result["success"] = True
        result["error"] = None
        logger.info(f"Baidu search library successful, found {len(result['results'])} results")
        return result
    else:
        logger.warning(
            f"Baidu search returned no results using baidusearch library. "
            f"Entering 90s degradation period and retrying query '{query}' with Baidu Official Search API..."
        )
        with _search_lock:
            _degradation_end_time = time.time() + 90.0

        _wait_rate_limit(query)
        return search_with_baidu_official(query, max_results=max_results)

    return result


def search_baidu_simple(query: str, max_results: int = 5) -> Dict[str, any]:
    """Search baidu simple helper."""
    return search_with_baidu(query=query, max_results=max_results)


def expand_query_with_llm(
    query: str, limit: int = 3, llm: Optional[any] = None
) -> List[str]:
    """Expand query with llm helper."""
    if llm is None:
        try:
            from osint_agents.utils.models import langchain_llm
            llm = langchain_llm
        except ImportError:
            logger.warning("Could not import langchain_llm for query expansion.")
            return [query]

    if not llm:
        return [query]

    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        from osint_agents.utils.json_utils import extract_json_from_text

        system_prompt = (
            f"You are a search expert. Your task is to expand the user's search query into up to {limit} distinct search queries "
            "focusing on getting high-quality context and landmark information.\n"
            "Each query should be a variation, translation, or synonym. Return ONLY a JSON array of strings: [\"query1\", \"query2\", ...]. "
            "Do not include any explanation or markdown formatting, just the raw JSON."
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Expand query: {query}"),
        ]

        response = llm.invoke(messages)
        response_text = getattr(response, "content", None) or str(response)

        json_str = extract_json_from_text(response_text)
        if json_str:
            expanded = json.loads(json_str)
            if isinstance(expanded, list):
                expanded_queries = [str(q).strip() for q in expanded if q]

                seen = set()
                result = []
                for q in [query] + expanded_queries:
                    q_normalized = q.lower().strip()
                    if q_normalized not in seen and q:
                        seen.add(q_normalized)
                        result.append(q)
                return result[:limit]
    except Exception as e:
        logger.error(f"Error expanding query: {e}", exc_info=True)

    return [query]


def search_with_baidu_expanded(
    query: str,
    max_results: int = 5,
    expand_query: bool = False,
    expansion_limit: int = 3,
    llm: Optional[any] = None,
) -> Dict[str, any]:
    """Search with baidu expanded helper."""
    if not expand_query:
        return search_with_baidu(query=query, max_results=max_results)

    expanded_queries = expand_query_with_llm(query, limit=expansion_limit, llm=llm)
    logger.info(f"Expanded query '{query}' to: {expanded_queries}")

    if len(expanded_queries) <= 1:
        return search_with_baidu(query=query, max_results=max_results)

    from concurrent.futures import ThreadPoolExecutor

    results_by_query = {}
    with ThreadPoolExecutor(max_workers=len(expanded_queries)) as executor:
        futures = {
            executor.submit(
                search_with_baidu,
                q,
                max_results,
            ): q
            for q in expanded_queries
        }
        for future in futures:
            q = futures[future]
            try:
                results_by_query[q] = future.result()
            except Exception as e:
                logger.error(f"Error in parallel search for query '{q}': {e}")
                results_by_query[q] = {
                    "query": q,
                    "results": [],
                    "success": False,
                    "error": str(e),
                }

    combined_results = []
    seen_urls = set()
    errors = []
    success = False

    for q in expanded_queries:
        res = results_by_query.get(q, {})
        if res.get("success"):
            success = True
        if res.get("error"):
            errors.append(f"{q}: {res['error']}")

        for item in res.get("results", []):
            url = item.get("url")
            if not url:
                continue
            norm_url = url.rstrip("/")
            if norm_url not in seen_urls:
                seen_urls.add(norm_url)
                combined_results.append(item)

    combined_results = combined_results[:max_results]

    return {
        "query": query,
        "expanded_queries": expanded_queries,
        "results": combined_results,
        "success": success,
        "error": "; ".join(errors) if errors else None,
    }
