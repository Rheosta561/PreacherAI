"""No-key web search limited to authoritative fitness and health sources."""
from __future__ import annotations

import asyncio
from urllib.parse import urlparse

from ddgs import DDGS

ALLOWED_DOMAINS = (
    "cdc.gov", "health.gov", "who.int", "pubmed.ncbi.nlm.nih.gov", "nih.gov",
    "acefitness.org", "acsm.org", "nhs.uk", "mayoclinic.org",
)


def _trusted_host(host: str) -> bool:
    host = host.lower().removeprefix("www.")
    return any(host == domain or host.endswith("." + domain) for domain in ALLOWED_DOMAINS)


def _search(query: str, max_results: int) -> list[dict[str, str]]:
    fitness_query = f"fitness exercise strength training physical activity {query}"
    results: list[dict[str, str]] = []
    with DDGS() as ddgs:
        for item in ddgs.text(fitness_query, max_results=min(max_results * 4, 20)):
            url = str(item.get("href", ""))
            host = urlparse(url).hostname or ""
            if not _trusted_host(host):
                continue
            results.append({
                "title": str(item.get("title", ""))[:240],
                "url": url,
                "snippet": str(item.get("body", ""))[:900],
                "source": host,
            })
            if len(results) >= max_results:
                break
    return results


async def fitness_web_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Search authoritative sites for exercise, strength training, and fitness guidance."""
    query = query.strip()[:240]
    if not query:
        return []
    return await asyncio.to_thread(_search, query, max(1, min(max_results, 6)))
