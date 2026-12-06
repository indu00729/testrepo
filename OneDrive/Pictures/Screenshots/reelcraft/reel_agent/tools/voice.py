"""Text-to-speech for the optional voiceover (English / Telugu).

English: Groq Orpheus TTS (same GROQ_API_KEY as the rest of the app).
         Fallback: Google Translate voice via `gTTS` (free, no key, lower quality).
Telugu:  Groq's TTS has no Telugu model (only English and Arabic), so Telugu uses `gTTS`.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

from .. import llm
from ..config import settings
from . import media

LANGUAGES = ("english", "telugu")
# Orpheus English voices on Groq
VOICES = {
    "female": ["autumn", "diana", "hannah"],
    "male": ["austin", "daniel", "troy"],
}
GROQ_LANGUAGES = {"english"}  # languages Groq can speak; others go straight to gTTS
MAX_CHARS = 190               # Orpheus rejects long inputs, so long scripts are sent in chunks
GTTS = {"english": ("en", "co.in"), "telugu": ("te", "com")}
WORDS_PER_SEC = {"english": 2.3, "telugu": 2}  # natural speaking pace, used to size the script
MAX_SPEEDUP = 1.35  # if the speech is longer than the reel, speed it up at most this much


def word_budget(language: str, seconds: float) -> int:
    return max(8, int((seconds - 0.8) * WORDS_PER_SEC[language]))


def _chunks(text: str) -> list[str]:
    """Split on sentence ends so each piece stays under MAX_CHARS."""
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        while len(sent) > MAX_CHARS:  # very long sentence: cut at a space
            cut = sent.rfind(" ", 0, MAX_CHARS) or MAX_CHARS
            parts.append(sent[:cut].strip()); sent = sent[cut:].strip()
        if cur and len(cur) + len(sent) + 1 > MAX_CHARS:
            parts.append(cur); cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return [p for p in parts if p]


def _groq(text: str, gender: str, out: str) -> None:
    voice = VOICES[gender][0]
    tmp = Path(tempfile.mkdtemp(prefix="tts_"))
    wavs = []
    for i, piece in enumerate(_chunks(text)):
        wav = tmp / f"p{i}.wav"
        resp = llm._call(
            llm.client().audio.speech.create,
            model=settings.groq_tts_model, voice=voice, input=piece, response_format="wav",
        )
        resp.write_to_file(str(wav))
        wavs.append(wav)
    if not wavs:
        raise RuntimeError("empty script")
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{w.as_posix()}'\n" for w in wavs))
    media.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
               "-ar", "44100", "-ac", "1", "-b:a", "128k", out])


def synthesize(text: str, language: str, gender: str, out_path: str) -> str:
    gender = gender if gender in ("female", "male") else "female"
    if language in GROQ_LANGUAGES:
        try:
            _groq(text, gender, out_path)
            if Path(out_path).stat().st_size < 1000:
                raise RuntimeError("empty audio")
            return out_path
        except Exception as e:
            print(f"  (Groq TTS failed, trying gTTS: {str(e)[:160]})")
    from gtts import gTTS
    lang, tld = GTTS[language]
    gTTS(text=text, lang=lang, tld=tld).save(out_path)
    return out_path


def fit_to(path: str, max_seconds: float) -> str:
    """Speed the speech up slightly if it is longer than the reel (the renderer trims any rest)."""
    dur = media.probe(path)["duration"]
    if dur <= max_seconds or max_seconds <= 0:
        return path
    factor = min(dur / max_seconds, MAX_SPEEDUP)
    tmp = str(Path(path).with_suffix(".fast.mp3"))
    media.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-filter:a", f"atempo={factor:.3f}", tmp])
    Path(tmp).replace(path)
    return path
