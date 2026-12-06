"""Suggest (never download or mix) trending songs that fit the media's mood.

  trending charts (trending_audio.py) + mood of the clip (from the planner)
        -> Groq picks the best fits FROM THAT LIST ONLY -> validated -> suggestions

The creator adds the chosen sound inside Instagram (licensed, and it gets the trending-audio boost).
"""
from __future__ import annotations

import json

from .. import llm
from ..config import settings
from . import trending_audio

SOURCE_LABEL = {"apple_music": "Apple Music", "spotify": "Spotify", "youtube": "YouTube"}

SYSTEM = """You are a music supervisor for Indian Instagram Reels.
You get the MOOD of a clip, its niche, the language preference, and a numbered list of songs that are
trending right now. Choose the songs that fit the clip best , if audio based on nichenot available in trending , look beyond trends, using ONLY ids from the list.
Fit means: matching mood , vibe, niche and energy, the language the audience speaks (see language_preference;
"auto" = the language spoken in the clip, else the caption language, else whatever fits), and a vibe
that works under a voiceover when voiceover=true (calmer, less dense vocals).
Use only what you reliably know about each song. If unsure of its language or mood, say "unknown".
Do not invent songs. Reply with ONE JSON object:
{"picks":[{"id":int,"language":str,"mood":str,"why":"one short sentence tied to this clip"}]}
Best fit first. Return exactly the number of picks requested (fewer only if the list is shorter)."""


def _trend_label(t: dict) -> str:
    tr = t.get("trend")
    if tr == "new":
        return "new on the charts"
    if isinstance(tr, int) and tr > 0:
        return f"climbing +{tr}"
    return ""


def _view(t: dict, why: str = "", language: str = "", mood: str = "") -> dict:
    return {
        "title": t["title"], "artist": t["artist"],
        "language": (language if language and language != "unknown" else t.get("language", "")) or "",
        "mood": mood if mood and mood != "unknown" else "",
        "why": why, "trend": _trend_label(t), "position": t.get("position"),
        "charts": [f"{SOURCE_LABEL.get(k, k)} #{v}" for k, v in t.get("sources", {}).items()],
        "ig_search": f"{t['title']} {t['artist']}".strip(),
    }


def suggest(mood: dict, niche: str, language: str, voiceover: bool, caption: str = "") -> dict:
    """-> {"suggestions": [...], "matched": bool, "fetched": str, "errors": {...}, "stale": bool}"""
    n = settings.music_suggestions
    data = trending_audio.get_trending(60)
    tracks = data["tracks"]
    out = {"suggestions": [], "matched": False, "fetched": data.get("fetched", ""),
           "errors": data.get("errors", {}), "stale": data.get("stale", False)}
    if not tracks:
        return out

    payload = json.dumps({
        "clip_mood": mood, "niche": niche, "language_preference": language, "voiceover": voiceover,
        "caption": caption[:200], "number_of_picks": n,
        "songs": [{"id": i, "title": t["title"], "artist": t["artist"], "language": t.get("language") or "?",
                   "charts": len(t.get("sources", {})), "trend": _trend_label(t)}
                  for i, t in enumerate(tracks)],
    }, ensure_ascii=False)
    try:
        picks = llm.chat_json(SYSTEM, payload, temperature=0.3).get("picks", [])
        seen: set[int] = set()
        for p in picks:
            i = p.get("id") if isinstance(p, dict) else None
            if isinstance(i, int) and 0 <= i < len(tracks) and i not in seen:
                seen.add(i)
                out["suggestions"].append(_view(
                    tracks[i], str(p.get("why", ""))[:160], str(p.get("language", "")).lower(),
                    str(p.get("mood", "")).lower()))
        out["suggestions"] = out["suggestions"][:n]
        out["matched"] = bool(out["suggestions"])
    except Exception as e:  # the AI step is a bonus; the chart itself is still useful
        print(f"  (music matching skipped: {e})")
    if not out["suggestions"]:
        out["suggestions"] = [_view(t) for t in tracks[:n]]  # plain chart order, not matched to the clip
    return out
