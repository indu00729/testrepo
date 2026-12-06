"""LangGraph nodes. Each takes the state and returns a partial state update."""
from __future__ import annotations

import json
import re
import time
import unicodedata
import zipfile
from pathlib import Path

from . import llm
from .config import settings
from .state import ReelState
from .tools import media, music_suggest, trends, voice

LANGUAGES = ["telugu", "tamil", "hindi", "english", "malayalam", "kannada", "marathi"]


def _note(state: ReelState, msg: str) -> list[str]:
    print(f"  • {msg}")
    return [*state.get("notes", []), msg]


def full_caption(state: ReelState) -> str:
    """Caption + hashtags, ready to paste."""
    return state["caption"] + "\n\n" + " ".join(f"#{t}" for t in state["hashtags"])


def reel_seconds(state: ReelState) -> float:
    if state.get("media_type") == "image":
        return float(settings.image_reel_seconds)
    return float(min(media.probe(state["input_path"])["duration"] or 0, settings.max_reel_seconds))


# 1 - understand the media ------------------------------------------------
def analyze_media(state: ReelState) -> dict:
    print("[1/7] Analyzing media")
    path = state["input_path"]
    mtype = media.detect_media_type(path)
    stem = re.sub(r"[^\w\-]+", "_", state.get("job_name") or Path(path).stem).strip("_")[:40] or "reel"
    work = settings.output_dir / f"{stem}_{int(time.time())}"
    work.mkdir(parents=True, exist_ok=True)

    frames = media.extract_frames(path, mtype, work / "frames")
    summary = llm.describe_images(
        frames,
        "These are frames from a short social media clip. In 3-4 sentences describe the "
        "subject, setting, mood (feeling and energy level), and any visible text. Be concrete.",
    )

    transcript = ""
    if mtype == "video" and media.probe(path)["has_audio"]:
        try:
            transcript = llm.transcribe(media.extract_audio(path, work))[:1500]
        except Exception as e:  # transcription is a bonus, never fatal
            print(f"  (transcription skipped: {e})")

    return {
        "media_type": mtype, "work_dir": str(work), "frames": frames,
        "visual_summary": summary, "transcript": transcript,
        "notes": _note(state, f"Detected {mtype}; visual summary ready"),
    }


# 2 - trend signals for hashtags (YouTube / Google) -------------------------
def fetch_trends(state: ReelState) -> dict:
    print("[2/7] Collecting hashtag trend signals (YouTube / Google Trends)")
    data = trends.collect()
    for err in data.get("errors", []):
        print(f"  (trend source skipped: {err})")
    return {"trends": data, "notes": _note(state, f"Trend signals for region {data['region']}")}


# 3 - caption variants, hashtags, mood, reach tips ----------------------------
# Generic mega-tags are useless for a small account (millions of posts per hour)
BANNED_TAGS = {
    "fyp", "foryou", "foryoupage", "viral", "viralreels", "trending", "trendingreels", "explore",
    "explorepage", "reels", "reel", "reelsinstagram", "reelitfeelit", "instagram", "instagood",
    "instadaily", "love", "follow", "followme", "like", "likeforlike", "photooftheday", "tbt",
    "instagramreels", "reelsvideo", "reelkarofeelkaro", "india", "indian",
}
# how many of each kind we want, in priority order (sum = MAX_HASHTAGS by default)
TAG_QUOTA = (("broad", 1), ("niche", 2), ("regional", 1), ("specific", 1))


def _clean_tags(tags, limit: int) -> list[str]:
    """Lowercase, no '#', unique, not banned. Keeps Indic scripts: their vowel signs are
    combining marks (Mn/Mc) which a plain regex word class would silently delete."""
    seen, out = set(), []
    for t in tags if isinstance(tags, list) else []:
        t = "".join(
            ch for ch in str(t).lstrip("#").strip().lower()
            if ch.isalnum() or ch == "_" or unicodedata.category(ch) in ("Mn", "Mc")
        )
        if not (3 <= len(t) <= 30) or t.isdigit() or t in BANNED_TAGS or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out[:limit]


def _build_hashtags(h, limit: int) -> list[str]:
    if isinstance(h, list):
        return _clean_tags(h, limit)
    h = h if isinstance(h, dict) else {}
    picked: list[str] = []
    for key, n in TAG_QUOTA:
        picked += _clean_tags(h.get(key), 99)[:n]
    leftovers = [t for v in h.values() for t in _clean_tags(v, 99)]
    return _clean_tags(picked + leftovers, limit)


def _clean_caption(text: str) -> str:
    text = re.sub(r"(?<!\S)#\S+", "", text or "")       # hashtags are added separately
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:1800]                                   # Instagram limit is 2200 incl. hashtags


PLAN_SYSTEM = """You are a senior Instagram Reels copywriter and organic-growth strategist for Indian creators
with SMALL accounts. Reply with ONE JSON object with exactly these keys:

"caption_variants": array of exactly 3 objects {"angle", "caption"} with angles
  "curiosity" (opens a loop the viewer wants closed), "relatable" (speaks to a feeling or identity
  the audience shares), "value" (one clear takeaway or tip). Every caption follows:
  1. Line 1 is the hook, under 90 characters, with 1-2 words people would actually search for
     (Instagram search reads caption text). No filler openers like "Hey guys" or "Check this out".
  2. Then 1-3 short lines that add something real, taken ONLY from visual_summary, speech_transcript,
     niche and topic_hint. Never invent facts, prices, places, results or claims.
  3. Last line is ONE specific call to action: a genuine question to answer in comments, or a
     reason to save or send it. No engagement bait ("like to win", "tag 3 friends", "follow for follow").
  4. At most 2 emojis in total. No hashtags inside the caption.
  5. LANGUAGE: caption_language_requested says which language. If it is "auto", write in the language
     spoken in the video, else the language of visible text, else English. Write regional languages in
     their native script. Light English mixing is natural for Indian audiences; keep niche keywords in English.
"hashtags": object with arrays "broad", "niche", "regional", "specific" (lowercase, no #):
  broad = 1 wide topic tag, niche = 2 community tags people really follow, regional = 1 tag tied to
  the caption language or region (empty array if nothing fits), specific = 1 tag describing this exact content.
  NEVER use mega-tags such as fyp, foryou, viral, trending, explore, reels, instagood, love.
  Use items from trending_tag_ideas only when they genuinely fit the content.
"mood": object describing the clip's feel, used to pick music: "mood" (one word, e.g. calm, joyful,
  nostalgic, energetic, romantic, motivational, emotional, funny), "energy" (integer 1-5),
  "vibe" (3-6 words), "language_spoken" (language of any speech in the clip, or "none").
"reach": object with "hook_text" (max 7 words to show as on-screen text in the first 2 seconds,
  in the caption language), "pinned_comment" (one genuine question that invites a real reply),
  "search_keywords" (array of 3 short phrases a viewer would type into Instagram search).
"reason": one sentence on why this hook suits the clip.
Output valid JSON only."""


def plan_content(state: ReelState) -> dict:
    print("[3/7] Writing captions, hashtags, mood, reach tips")
    t = state.get("trends") or {}
    cap_lang = (state.get("caption_language") or settings.default_caption_language or "auto").lower()
    transcript = state.get("transcript", "")

    user = json.dumps({
        "niche": state.get("niche") or settings.default_niche,
        "topic_hint": state.get("topic_hint", ""),
        "media_type": state.get("media_type"),
        "visual_summary": state.get("visual_summary", ""),
        "speech_transcript": transcript,
        "caption_language_requested": cap_lang,
        "trending_tag_ideas": t.get("youtube_tags", [])[:25],
        "trending_searches_today": t.get("search_trends", [])[:8],
        "hashtag_limit": settings.max_hashtags,
    }, ensure_ascii=False)

    plan = llm.chat_json(PLAN_SYSTEM, user, temperature=0.8)

    variants = []
    for v in (plan.get("caption_variants") or [])[:3]:
        text = _clean_caption(v.get("caption", "") if isinstance(v, dict) else str(v))
        if text:
            variants.append({"angle": str(v.get("angle", ""))[:20] if isinstance(v, dict) else "", "caption": text})
    if not variants and plan.get("caption"):
        variants = [{"angle": "", "caption": _clean_caption(plan["caption"])}]
    if not variants:
        raise RuntimeError("The AI returned no caption. Please try again.")

    hashtags = _build_hashtags(plan.get("hashtags"), settings.max_hashtags)

    m = plan.get("mood") if isinstance(plan.get("mood"), dict) else {}
    try:
        energy = max(1, min(5, int(m.get("energy", 3))))
    except (TypeError, ValueError):
        energy = 3
    mood = {"mood": str(m.get("mood", "")).lower()[:24], "energy": energy,
            "vibe": str(m.get("vibe", ""))[:60], "language_spoken": str(m.get("language_spoken", "none")).lower()[:20]}

    r = plan.get("reach") if isinstance(plan.get("reach"), dict) else {}
    kws = [str(k)[:40] for k in (r.get("search_keywords") or []) if str(k).strip()][:3]
    reach = {"hook_text": str(r.get("hook_text", ""))[:60], "pinned_comment": str(r.get("pinned_comment", ""))[:200],
             "search_keywords": kws}

    best_time = ("New account: test 3 time slots (e.g. 12:00, 18:00, 21:00 local) over 2 weeks and compare "
                 "reach in Instagram Insights - nobody can know your best time in advance")
    return {
        "caption": variants[0]["caption"], "caption_variants": variants, "hashtags": hashtags,
        "mood": mood, "reach": reach, "best_post_time": best_time,
        "notes": _note(state, f"Mood: {mood['mood'] or '-'} / energy {mood['energy']}"),
    }


# 4 - suggest trending music (nothing is added to the reel) -----------------------
def suggest_music(state: ReelState) -> dict:
    print("[4/7] Matching trending music to the clip's mood")
    voiceover = (state.get("voiceover") or "off") != "off"
    cap_lang = (state.get("caption_language") or "auto").lower()
    lang = cap_lang if cap_lang != "auto" else (state.get("mood", {}).get("language_spoken") or "auto")
    if lang in ("none", ""):
        lang = "auto"
    res = music_suggest.suggest(state.get("mood", {}), state.get("niche") or settings.default_niche,
                                lang, voiceover, state.get("caption", ""))
    if res["suggestions"]:
        how = "matched to your clip" if res["matched"] else "chart order (AI matching unavailable)"
        note = f"{len(res['suggestions'])} trending songs suggested - {how}"
        if res["stale"]:
            note += "; chart data is from an earlier refresh"
    else:
        note = "Could not load the music charts right now - choose a trending sound inside Instagram"
    return {"music": res, "notes": _note(state, note)}


# 5 - optional voiceover ------------------------------------------------------------
VO_SYSTEM = """You write short spoken voiceover scripts for Instagram Reels.
Reply with ONE JSON object: {"script": "..."}.
Rules:
- At most max_words words. Plain spoken sentences, no emojis, no hashtags, no stage directions.
- First sentence is a hook that makes people keep watching. End with one short call to action.
- Use ONLY facts from visual_summary, speech_transcript, niche and topic_hint. Never invent facts.
- If the clip already has speech, add to it instead of repeating it.
- LANGUAGE is script_language. For "telugu": write ENTIRELY in Telugu script (తెలుగు), simple everyday
  spoken Telugu; write any English words in Telugu script too, no Latin letters. For "english": simple,
  friendly Indian English."""


def _clean_script(text: str) -> str:
    text = re.sub(r"(?<!\S)#\S+", "", text or "")
    keep = "".join(ch for ch in text if ch.isalnum() or ch in " \n.,!?'-:;" or unicodedata.category(ch) in ("Mn", "Mc"))
    return re.sub(r"\s+", " ", keep).strip()


def _telugu_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("\u0c00" <= c <= "\u0c7f" for c in letters) / len(letters) if letters else 0.0


def make_voiceover(state: ReelState) -> dict:
    lang = (state.get("voiceover") or "off").lower()
    if lang not in voice.LANGUAGES:
        print("[5/7] Voiceover: off")
        return {"notes": _note(state, "Voiceover off - original audio kept")}
    print(f"[5/7] Writing and recording {lang} voiceover")
    try:
        seconds = reel_seconds(state)
        budget = voice.word_budget(lang, seconds)
        payload = json.dumps({
            "script_language": lang, "max_words": budget, "niche": state.get("niche") or settings.default_niche,
            "topic_hint": state.get("topic_hint", ""), "visual_summary": state.get("visual_summary", ""),
            "speech_transcript": state.get("transcript", ""), "caption": state.get("caption", "")[:300],
        }, ensure_ascii=False)
        script = ""
        for _ in range(2):  # one retry if the model ignores the script rule
            script = _clean_script(str(llm.chat_json(VO_SYSTEM, payload, temperature=0.6).get("script", "")))
            if script and (lang != "telugu" or _telugu_ratio(script) >= 0.6):
                break
            script = ""
        if not script:
            raise RuntimeError(f"the AI did not produce a usable {lang} script")
        words = script.split()
        if len(words) > int(budget * 1.3):  # safety net; speed-up handles small overruns
            script = " ".join(words[: int(budget * 1.3)]).rstrip(",;:-") + "."
        out = str(Path(state["work_dir"]) / "voiceover.mp3")
        voice.synthesize(script, lang, state.get("voice_gender") or "female", out)
        voice.fit_to(out, seconds - 0.4)
        notes = _note(state, f"Voiceover recorded ({lang}, {len(script.split())} words)")
        if len(state.get("transcript", "").strip()) > 20:
            notes = [*notes, "Your clip already has speech - its audio is lowered to 20% under the voiceover"]
        return {"voiceover_script": script, "voiceover_path": out, "notes": notes}
    except Exception as e:  # never let the voiceover kill the reel
        print(f"  (voiceover failed: {e})")
        return {"voiceover_script": "", "voiceover_path": "",
                "notes": _note(state, f"Voiceover failed ({str(e)[:100]}) - reel keeps its original audio")}


# 6 - render --------------------------------------------------------------------
def render_reel(state: ReelState) -> dict:
    print("[6/7] Rendering 1080x1920 reel with ffmpeg")
    out = str(Path(state["work_dir"]) / "reel.mp4")
    media.build_reel(
        state["input_path"], out, state["media_type"], voiceover_path=state.get("voiceover_path") or None,
        max_seconds=settings.max_reel_seconds, image_seconds=settings.image_reel_seconds,
    )
    return {"reel_path": out, "notes": _note(state, f"Reel rendered: {out}")}


# 7 - reach checks + post guide + package -------------------------------------------
def reach_checks(state: ReelState) -> list[dict]:
    secs = reel_seconds(state)
    hook = state["caption"].split("\n", 1)[0]
    n_tags = len(state["hashtags"])
    return [
        {"ok": secs <= 30, "text": f"Length {secs:.0f}s - " + ("short reels are easier to watch to the end"
                                                              if secs <= 30 else "try trimming to 30s or less; watch-through matters")},
        {"ok": len(hook) <= 90, "text": f"Hook line is {len(hook)} characters" + ("" if len(hook) <= 90 else " (aim for 90 or fewer)")},
        {"ok": 3 <= n_tags <= 5, "text": f"{n_tags} specific hashtags, no mega-tags" if 3 <= n_tags <= 5 else f"{n_tags} hashtags (3-5 works best)"},
        {"ok": bool(state.get("voiceover_path")) or len(state.get("transcript", "").strip()) > 20,
         "text": "Has spoken audio" if (state.get("voiceover_path") or len(state.get("transcript", "").strip()) > 20)
                 else "No speech: add the hook text on screen so silent viewers get it"},
    ]


def post_guide(state: ReelState, checks: list[dict]) -> str:
    reach, music = state.get("reach", {}), state.get("music", {})
    L = ["POST GUIDE", "=" * 10, ""]
    if reach.get("hook_text"):
        L += [f"On-screen hook text (first 2 seconds, add it in the Instagram editor): {reach['hook_text']}"]
    if reach.get("pinned_comment"):
        L += [f"Pinned first comment: {reach['pinned_comment']}"]
    if reach.get("search_keywords"):
        L += ["Words people search for (already worked into the caption where they fit): " + ", ".join(reach["search_keywords"])]
    L += ["", "MUSIC SUGGESTIONS (trending in India right now - nothing is mixed into reel.mp4)"]
    for i, s in enumerate(music.get("suggestions", []), 1):
        extra = " | ".join(x for x in (s.get("trend"), s.get("language"), s.get("mood"), ", ".join(s.get("charts", []))) if x)
        L += [f"{i}. {s['title']} - {s['artist']}" + (f"  [{extra}]" if extra else "")]
        if s.get("why"):
            L += [f"   why: {s['why']}"]
        L += [f"   search in Instagram: {s['ig_search']}"]
    if not music.get("suggestions"):
        L += ["(charts unavailable - open Reels > Add audio and pick one with the trending arrow)"]
    L += ["", "How to add: Instagram > Reels > upload reel.mp4 > Add audio > search the title > "
          "choose a version with the trending arrow. Keep music low (about 10-20%) so the voiceover stays clear.",
          "These are music-platform charts, a proxy: Instagram publishes no trending-audio list.", "",
          "CHECKS"]
    L += [("[x] " if c["ok"] else "[ ] ") + c["text"] for c in checks]
    L += ["", "BEFORE YOU POST",
          "- Post the file from this package: no watermarks from other apps.",
          "- Reply to every comment in the first hour; replies and shares are strong signals.",
          "- Share it to your Story and send it to 2-3 people who would really like it.",
          "- Check Insights after 48h: watch time and shares tell you what to repeat.",
          "- " + state.get("best_post_time", "")]
    return "\n".join(L)


def save_package(state: ReelState) -> dict:
    print("[7/7] Saving package")
    cap = full_caption(state)
    pkg = Path(state["work_dir"])
    files = [Path(state["reel_path"])]

    cover = media.make_cover(state["reel_path"], str(pkg / "cover.jpg"))
    files.append(Path(cover))

    (pkg / "caption.txt").write_text(cap, encoding="utf-8")
    files.append(pkg / "caption.txt")

    checks = reach_checks(state)
    (pkg / "post_guide.txt").write_text(post_guide(state, checks), encoding="utf-8")
    files.append(pkg / "post_guide.txt")

    if state.get("voiceover_path") and Path(state["voiceover_path"]).exists():
        (pkg / "voiceover_script.txt").write_text(state.get("voiceover_script", ""), encoding="utf-8")
        files += [Path(state["voiceover_path"]), pkg / "voiceover_script.txt"]

    (pkg / "details.json").write_text(json.dumps({
        "caption": state["caption"], "caption_variants": state.get("caption_variants"),
        "hashtags": state["hashtags"], "mood": state.get("mood"), "reach": state.get("reach"),
        "reach_checks": checks, "music_suggestions": state.get("music"),
        "voiceover_script": state.get("voiceover_script", ""),
        "best_post_time": state.get("best_post_time"), "visual_summary": state.get("visual_summary"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    files.append(pkg / "details.json")

    zip_path = pkg / f"reelcraft_{pkg.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)

    print("\n" + "-" * 60 + f"\n{cap}\n" + "-" * 60)
    return {"package_dir": str(pkg), "zip_path": str(zip_path), "cover_path": cover,
            "reach": {**state.get("reach", {}), "checks": checks},
            "notes": _note(state, f"Package saved: {zip_path.name}")}
