from __future__ import annotations

from typing import Any, TypedDict


class ReelState(TypedDict, total=False):
    # inputs
    input_path: str
    media_type: str        # "video" | "image"
    niche: str
    topic_hint: str
    caption_language: str  # telugu|tamil|hindi|english|malayalam|kannada|marathi|auto
    voiceover: str         # off | english | telugu
    voice_gender: str      # female | male
    job_name: str          # friendly name used for the output folder / zip

    # analysis
    frames: list[str]
    transcript: str
    visual_summary: str
    trends: dict[str, Any]

    # plan
    caption: str
    caption_variants: list[dict[str, Any]]
    hashtags: list[str]
    mood: dict[str, Any]
    reach: dict[str, Any]
    best_post_time: str

    # music suggestions (nothing is added to the reel)
    music: dict[str, Any]

    # voiceover
    voiceover_script: str
    voiceover_path: str

    # outputs
    work_dir: str
    reel_path: str
    cover_path: str
    package_dir: str
    zip_path: str
    notes: list[str]
