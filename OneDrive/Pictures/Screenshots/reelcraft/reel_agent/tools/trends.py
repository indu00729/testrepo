"""Free trend signals used for hashtag ideas and music direction.

None of these are Instagram's own data (Instagram exposes no trends API), so the
agent treats them as *inputs to the LLM*, not as ground truth.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter

import requests

from ..config import settings

YT_URL = "https://www.googleapis.com/youtube/v3/videos"


def _youtube(category: str | None, region: str, limit: int = 30) -> list[dict]:
    if not settings.youtube_api_key:
        return []
    params = {
        "part": "snippet", "chart": "mostPopular", "regionCode": region,
        "maxResults": limit, "key": settings.youtube_api_key,
    }
    if category:
        params["videoCategoryId"] = category
    r = requests.get(YT_URL, params=params, timeout=10)
    r.raise_for_status()
    return [i["snippet"] for i in r.json().get("items", [])]


def google_trending_searches(region: str) -> list[str]:
    """Daily trending searches (public RSS, no key)."""
    r = requests.get(f"https://trends.google.com/trending/rss?geo={region}", timeout=10)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    return [(i.findtext("title") or "").strip() for i in root.iter("item")][:20]


def collect(region: str | None = None) -> dict:
    region = region or settings.trend_region
    out: dict = {"region": region, "youtube_tags": [], "trending_music": [], "search_trends": []}

    for name, fn in (
        ("youtube", lambda: _youtube(None, region)),
        ("youtube_music", lambda: _youtube("10", region, 15)),
        ("google", lambda: google_trending_searches(region)),
    ):
        try:
            data = fn()
        except Exception as e:
            out.setdefault("errors", []).append(f"{name}: {e}")
            continue
        if name == "youtube":
            c: Counter = Counter()
            for s in data:
                c.update(t.lower().strip() for t in s.get("tags", []) if 2 < len(t) <= 25)
            out["youtube_tags"] = [t for t, _ in c.most_common(40)]
        elif name == "youtube_music":
            out["trending_music"] = [s["title"] for s in data][:10]
        else:
            out["search_trends"] = data
    return out
