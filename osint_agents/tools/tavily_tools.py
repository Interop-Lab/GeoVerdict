"""Tavily web-search helpers with optional query expansion."""

import os
from typing import Dict, List, Optional, Literal
import json
from dotenv import load_dotenv
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)

load_dotenv()

try:
    from tavily import TavilyClient

    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    logger.warning(
        "tavily-python package not installed. Install it with: pip install tavily-python"
    )


def search_with_tavily(
    query: str,
    search_depth: Literal["basic", "advanced"] = "basic",
    max_results: int = 5,
    include_answer: bool = True,
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    include_raw_content: bool = False,
) -> Dict[str, any]:
    """Search with tavily helper."""
    result = {
        "query": query,
        "answer": None,
        "results": [],
        "success": False,
        "error": None,
    }

    if not TAVILY_AVAILABLE:
        result["error"] = (
            "Tavily Python package not installed. Please install it with: pip install tavily-python"
        )
        return result

    try:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            result["error"] = (
                "TAVILY_API_KEY environment variable not set. Please set it to use Tavily search."
            )
            logger.warning("TAVILY_API_KEY not found in environment variables")
            return result

        client = TavilyClient(api_key=api_key)

        search_params = {
            "query": query,
            "search_depth": search_depth,
            "max_results": max_results,
            "include_answer": include_answer,
            "include_raw_content": include_raw_content,
        }

        if include_domains:
            search_params["include_domains"] = include_domains
        if exclude_domains:
            search_params["exclude_domains"] = exclude_domains

        logger.info(
            f"Searching Tavily with query: {query}, depth: {search_depth}, max_results: {max_results}"
        )
        response = client.search(**search_params)

        if response:
            if include_answer and "answer" in response:
                result["answer"] = response.get("answer", "")

            if "results" in response:
                for item in response["results"]:
                    result_item = {
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "content": item.get("content", ""),
                        "score": item.get("score", 0.0),
                    }
                    if include_raw_content and "raw_content" in item:
                        result_item["raw_content"] = item.get("raw_content", "")
                    result["results"].append(result_item)

            result["success"] = True
            logger.info(
                f"Tavily search successful, found {len(result['results'])} results"
            )

        else:
            result["error"] = "Empty response from Tavily API"
            logger.warning("Tavily API returned empty response")

    except Exception as e:
        error_msg = f"Tavily search error: {str(e)}"
        result["error"] = error_msg
        logger.error(error_msg, exc_info=True)

    return result


def search_tavily_simple(query: str, max_results: int = 5) -> Dict[str, any]:
    """Search tavily simple helper."""
    return search_with_tavily(
        query=query,
        search_depth="basic",
        max_results=max_results,
        include_answer=True,
        include_raw_content=False,
    )


def expand_query_with_llm(query: str, limit: int = 3, llm: Optional[any] = None) -> List[str]:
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
            "Each query should be a variation, translation, or synonym. For example, if the query is 'Eiffel Tower', "
            "you might output: ['Eiffel Tower Paris', 'Tour Eiffel', 'Eiffel Tower history'].\n"
            "Return ONLY a JSON array of strings: [\"query1\", \"query2\", ...]. "
            "Do not include any explanation or markdown formatting, just the raw JSON."
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Expand query: {query}")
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


def search_with_tavily_expanded(
    query: str,
    search_depth: Literal["basic", "advanced"] = "basic",
    max_results: int = 5,
    include_answer: bool = True,
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    include_raw_content: bool = False,
    expand_query: bool = False,
    expansion_limit: int = 3,
    llm: Optional[any] = None,
) -> Dict[str, any]:
    """Search with tavily expanded helper."""
    if not expand_query:
        return search_with_tavily(
            query=query,
            search_depth=search_depth,
            max_results=max_results,
            include_answer=include_answer,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            include_raw_content=include_raw_content,
        )

    expanded_queries = expand_query_with_llm(query, limit=expansion_limit, llm=llm)
    logger.info(f"Expanded query '{query}' to: {expanded_queries}")

    if len(expanded_queries) <= 1:
        return search_with_tavily(
            query=query,
            search_depth=search_depth,
            max_results=max_results,
            include_answer=include_answer,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            include_raw_content=include_raw_content,
        )

    from concurrent.futures import ThreadPoolExecutor
    
    results_by_query = {}
    with ThreadPoolExecutor(max_workers=len(expanded_queries)) as executor:
        futures = {
            executor.submit(
                search_with_tavily,
                q,
                search_depth,
                max_results,
                include_answer,
                include_domains,
                exclude_domains,
                include_raw_content,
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
                    "answer": None,
                    "results": [],
                    "success": False,
                    "error": str(e),
                }

    combined_results = []
    seen_urls = set()
    answers = []
    errors = []
    success = False

    for q in expanded_queries:
        res = results_by_query.get(q, {})
        if res.get("success"):
            success = True
        if res.get("error"):
            errors.append(f"{q}: {res['error']}")
        if res.get("answer"):
            answers.append(f"[{q}] {res['answer']}")

        for item in res.get("results", []):
            url = item.get("url")
            if not url:
                continue
            norm_url = url.rstrip("/")
            if norm_url not in seen_urls:
                seen_urls.add(norm_url)
                combined_results.append(item)

    combined_results.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    combined_results = combined_results[:max_results]

    merged_answer = "\n\n".join(answers) if answers else None

    return {
        "query": query,
        "expanded_queries": expanded_queries,
        "answer": merged_answer,
        "results": combined_results,
        "success": success,
        "error": "; ".join(errors) if errors else None,
    }

