"""CLI entry point.

  python main.py input/clip.mp4 --niche fitness                      # reel + caption + music suggestions
  python main.py input/clip.mp4 --voiceover telugu --voice male      # add a Telugu voiceover
  python main.py input/photo.jpg --voiceover english --caption-language english
"""
from __future__ import annotations

import argparse
import sys

from reel_agent.config import settings


def main() -> None:
    p = argparse.ArgumentParser(description="Turn a video/photo into an Instagram-ready Reel package")
    p.add_argument("input", help="path to .mp4/.mov/... or .jpg/.png/...")
    p.add_argument("--niche", help="e.g. fitness, food, travel, tech")
    p.add_argument("--topic", help="optional extra context for the caption")
    p.add_argument("--voiceover", choices=["off", "english", "telugu"], default="off")
    p.add_argument("--voice", choices=["female", "male"], default="female")
    p.add_argument("--caption-language", default=settings.default_caption_language)
    args = p.parse_args()

    try:
        from reel_agent.graph import build_graph

        result = build_graph().invoke({
            "input_path": args.input,
            "niche": args.niche or settings.default_niche,
            "topic_hint": args.topic or "",
            "caption_language": args.caption_language,
            "voiceover": args.voiceover,
            "voice_gender": args.voice,
            "notes": [],
        })
        print(f"\nDone. Package folder: {result['package_dir']}")
        print("  reel.mp4 = the video | caption.txt = paste as caption | post_guide.txt = music suggestions + tips")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
