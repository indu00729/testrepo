from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # Groq (free tier)
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_text_model: str = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-20b")
    groq_vision_model: str = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
    groq_whisper_model: str = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
    groq_tts_model: str = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")

    # Trends
    youtube_api_key: str = os.getenv("YOUTUBE_API_KEY", "")
    trend_region: str = os.getenv("TREND_REGION", "IN").upper()
    trending_ttl_hours: float = float(os.getenv("TRENDING_TTL_HOURS", "12"))

    # Behaviour
    default_niche: str = os.getenv("DEFAULT_NICHE", "lifestyle")
    default_caption_language: str = os.getenv("DEFAULT_CAPTION_LANGUAGE", "auto").lower()
    max_hashtags: int = int(os.getenv("MAX_HASHTAGS", "5"))
    max_reel_seconds: int = int(os.getenv("MAX_REEL_SECONDS", "60"))
    image_reel_seconds: int = int(os.getenv("IMAGE_REEL_SECONDS", "8"))
    music_suggestions: int = int(os.getenv("MUSIC_SUGGESTIONS", "5"))

    # Web app
    web_host: str = os.getenv("WEB_HOST", "127.0.0.1")
    web_port: int = int(os.getenv("WEB_PORT", "8000"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "300"))
    no_browser: bool = os.getenv("NO_BROWSER", "0") == "1"

    # Paths
    data_dir: Path = ROOT / "data"
    input_dir: Path = ROOT / "input"
    output_dir: Path = ROOT / "output"


settings = Settings()
