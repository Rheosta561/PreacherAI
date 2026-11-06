"""No-key web search limited to authoritative fitness and health sources."""
from __future__ import annotations

import asyncio
import re
from urllib.parse import parse_qs, urlparse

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


def _youtube_video_url(value: str) -> str | None:
    """Normalize a discovered video URL and reject non-YouTube or malformed IDs."""
    try:
        parsed = urlparse(value)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower().removeprefix("www.")
    video_id = ""
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]
    elif host in {"youtube.com", "m.youtube.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif parsed.path.startswith(("/embed/", "/shorts/", "/live/")):
            video_id = parsed.path.split("/", 2)[2].split("/", 1)[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        return None
    return f"https://www.youtube.com/watch?v={video_id}"


def _search_youtube_videos(query: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    # Search results are restricted to YouTube and normalized to the exact URL
    # accepted by the workout split API; never synthesize an ID or URL.
    with DDGS(timeout=5) as ddgs:
        videos = ddgs.videos(
            f"{query} exercise tutorial proper form",
            max_results=min(max_results * 3, 12),
            safesearch="moderate",
            license_videos="youtube",
        )
    for video in videos:
        url = _youtube_video_url(str(video.get("content", "")))
        if not url:
            url = _youtube_video_url(str(video.get("embed_url", "")))
        if not url:
            continue
        results.append({
            "title": str(video.get("title", ""))[:240],
            "url": url,
            "snippet": str(video.get("description", ""))[:600],
            "source": "youtube.com",
            "duration": str(video.get("duration", ""))[:40],
            "publisher": str(video.get("publisher", ""))[:120],
        })
        if len(results) >= max_results:
            break
    return results


async def youtube_video_search(query: str, max_results: int = 3) -> list[dict[str, str]]:
    """Find relevant YouTube exercise demonstrations with verified YouTube URLs."""
    query = query.strip()[:200]
    if not query:
        return []
    try:
        return await asyncio.to_thread(
            _search_youtube_videos, query, max(1, min(max_results, 4))
        )
    except Exception:
        # Search is an enrichment. A search outage must not prevent a valid
        # workout change from proceeding without video links.
        return []
