"""What is trending in music right now (India by default). Free sources, no downloads.

Adapted from the 'India Trending Audio Discovery Agent':
  Apple Music chart + Spotify chart (kworb) + YouTube music chart (optional key)
  -> merged and scored -> momentum vs. the previous refresh -> cached for a few hours.

Instagram has no public trending-audio API, so these music-platform charts are a PROXY.
The creator confirms the final pick in Instagram (Reels > Add audio > search; trending arrow).
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from difflib import SequenceMatcher

import requests
from bs4 import BeautifulSoup

from ..config import settings

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}
CACHE = "trending_cache.json"
HISTORY = "trending_history.json"

# Apple labels regional songs with the industry/language as the genre
GENRE_TO_LANG = {
    "telugu": "telugu", "tollywood": "telugu", "tamil": "tamil", "kollywood": "tamil",
    "hindi": "hindi", "bollywood": "hindi", "malayalam": "malayalam", "mollywood": "malayalam",
    "kannada": "kannada", "sandalwood": "kannada", "marathi": "marathi",
}


def _get(url: str, **kw) -> requests.Response:
    r = requests.get(url, headers=HEADERS, timeout=20, **kw)
    r.raise_for_status()
    return r


# ───────────────────────── sources: each returns [{title, artist, source, rank, language}] ─────────────────────────
def apple_music() -> list[dict]:
    url = f"https://rss.applemarketingtools.com/api/v2/{settings.trend_region.lower()}/music/most-played/50/songs.json"
    rows = []
    for i, x in enumerate(_get(url).json()["feed"]["results"], 1):
        lang = ""
        for g in x.get("genres") or []:
            lang = lang or GENRE_TO_LANG.get(str(g.get("name", "")).lower(), "")
        rows.append({"title": x["name"], "artist": x["artistName"], "source": "apple_music", "rank": i, "language": lang})
    return rows


def spotify_kworb() -> list[dict]:
    """Spotify daily chart, scraped from kworb.net. If the page layout changes, fix the selectors here."""
    soup = BeautifulSoup(_get(f"https://kworb.net/spotify/country/{settings.trend_region.lower()}_daily.html").text, "html.parser")
    rows = []
    for tr in soup.select("table tr"):
        tds = tr.find_all("td")
        if len(tds) < 3:
            continue
        text = tds[2].get_text(" ", strip=True)
        if " - " not in text:
            continue
        artist, title = text.split(" - ", 1)
        rows.append({"title": title.strip(), "artist": artist.strip(), "source": "spotify", "rank": len(rows) + 1, "language": ""})
        if len(rows) >= 50:
            break
    return rows


def _split_yt_title(raw: str, channel: str) -> tuple[str, str]:
    cleaned = re.sub(r"[\(\[].*?[\)\]]", "", raw)
    parts = [p.strip() for p in cleaned.split("|") if p.strip()]
    first = parts[0] if parts else cleaned.strip()
    if " - " in first:
        artist, title = first.split(" - ", 1)
        return artist.strip(), title.strip()
    artist = parts[1] if len(parts) > 1 else re.sub(r"(?i)\s*-\s*topic|vevo|official", "", channel).strip()
    return artist, first


def youtube_music() -> list[dict]:
    if not settings.youtube_api_key:
        return []
    items = _get("https://www.googleapis.com/youtube/v3/videos", params={
        "part": "snippet", "chart": "mostPopular", "regionCode": settings.trend_region,
        "videoCategoryId": "10", "maxResults": 50, "key": settings.youtube_api_key,
    }).json().get("items", [])
    rows = []
    for i, v in enumerate(items, 1):
        artist, title = _split_yt_title(v["snippet"]["title"], v["snippet"]["channelTitle"])
        rows.append({"title": title, "artist": artist, "source": "youtube", "rank": i, "language": ""})
    return rows


SOURCES = {"apple_music": apple_music, "spotify": spotify_kworb, "youtube": youtube_music}


# ───────────────────────── merge + score ─────────────────────────
def norm(s: str) -> str:
    s = re.sub(r"\(.*?\)|\[.*?\]|-\s*from\b.*$", "", (s or "").lower())
    s = re.sub(r"\b(feat|ft)\b.*", "", s)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s)).strip()


def _same(a: dict, b: dict) -> bool:
    if SequenceMatcher(None, a["_t"], b["_t"]).ratio() < 0.88:
        return False
    if not a["_a"] or not b["_a"]:
        return True
    return a["_a"] in b["_a"] or b["_a"] in a["_a"] or SequenceMatcher(None, a["_a"], b["_a"]).ratio() >= 0.6


DEPTH = 100  # songs kept per chart; define this near CACHE / HISTORY at the top of the file

def merge_and_score(raw: list[dict], previous: dict[str, int] | None = None) -> list[dict]:
    """One row per song. Score = chart strength summed over sources (+0.5 per extra source).
    trend = positions climbed since the last refresh ('new' if it just entered the charts)."""
    clusters: list[dict] = []
    for r in raw:
        item = {"_t": norm(r["title"]), "_a": norm(r["artist"])}
        for c in clusters:
            if _same(c, item):
                c["sources"][r["source"]] = r["rank"]
                c["language"] = c["language"] or r.get("language", "")
                break
        else:
            clusters.append({**item, "title": r["title"], "artist": r["artist"],
                             "language": r.get("language", ""), "sources": {r["source"]: r["rank"]}})
    for c in clusters:
        # rank 1 = 1.0, rank DEPTH = 0.01 (never negative); +0.5 for each extra chart the song is on
        c["score"] = round(
            sum(max(0.0, (DEPTH + 1 - rk) / DEPTH) for rk in c["sources"].values())
            + 0.5 * (len(c["sources"]) - 1), 3)
    clusters.sort(key=lambda c: c["score"], reverse=True)
    for pos, c in enumerate(clusters, 1):
        c["position"] = pos
        if previous:
            old = previous.get(c["_t"])
            c["trend"] = "new" if old is None else old - pos  # positive = climbing
    return clusters


# ───────────────────────── cached public entry point ─────────────────────────
def _read(name: str):
    try:
        return json.loads((settings.data_dir / name).read_text(encoding="utf-8"))
    except Exception:
        return None


def _write(name: str, obj) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def get_trending(limit: int = 30) -> dict:
    """{'tracks': [...], 'fetched': iso time, 'errors': {...}, 'stale': bool}. Never raises:
    a failed refresh falls back to the last saved copy, and to an empty list if there is none."""
    cached = _read(CACHE)
    ttl = settings.trending_ttl_hours * 3600
    if cached and cached.get("region") == settings.trend_region and time.time() - cached.get("ts", 0) < ttl:
        return {**cached, "tracks": cached["tracks"][:limit], "stale": False}

    raw, errors = [], {}
    for name, fn in SOURCES.items():
        try:
            raw += fn()
        except Exception as e:
            errors[name] = str(e)[:120]
    if not raw:
        if cached and cached.get("tracks"):
            return {**cached, "tracks": cached["tracks"][:limit], "errors": errors, "stale": True}
        return {"tracks": [], "errors": errors, "stale": True, "region": settings.trend_region}

    history = _read(HISTORY) or {}
    previous = history[sorted(history)[-1]] if history else None
    tracks = merge_and_score(raw, previous)[:50]
    history[date.today().isoformat()] = {c["_t"]: c["position"] for c in tracks}
    _write(HISTORY, dict(sorted(history.items())[-14:]))
    for c in tracks:
        c.pop("_t"); c.pop("_a")
    data = {"region": settings.trend_region, "ts": time.time(), "fetched": time.strftime("%Y-%m-%d %H:%M"),
            "errors": errors, "tracks": tracks}
    _write(CACHE, data)
    return {**data, "tracks": tracks[:limit], "stale": False}
