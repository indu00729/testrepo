"""ffmpeg helpers: probe, frame extraction, 9:16 Reel rendering (optional voiceover mix)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp"}

W, H, FPS = 1080, 1920, 30


def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{p.stderr[-1500:]}")
    return p.stdout


def detect_media_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in VIDEO_EXT:
        return "video"
    if ext in IMAGE_EXT:
        return "image"
    raise ValueError(f"Unsupported file type: {ext}")


def probe(path: str) -> dict:
    out = run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path]
    )
    info = json.loads(out)
    return {
        "duration": float(info.get("format", {}).get("duration") or 0),
        "has_audio": any(s.get("codec_type") == "audio" for s in info.get("streams", [])),
    }


def extract_frames(path: str, media_type: str, out_dir: Path, n: int = 3) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[str] = []
    if media_type == "image":
        out = out_dir / "frame_0.jpg"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", "scale=768:-2", str(out)])
        return [str(out)]
    duration = probe(path)["duration"] or 1
    for i, frac in enumerate([0.15, 0.5, 0.85][:n]):
        out = out_dir / f"frame_{i}.jpg"
        run([
            "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{duration * frac:.2f}",
            "-i", path, "-frames:v", "1", "-vf", "scale=768:-2", str(out),
        ])
        frames.append(str(out))
    return frames


def extract_audio(path: str, out_dir: Path) -> str:
    """Mono 16 kHz MP3 - small enough for Groq's Whisper upload limit."""
    out = out_dir / "speech.mp3"
    run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn", "-ac", "1",
        "-ar", "16000", "-b:a", "48k", str(out),
    ])
    return str(out)


def build_reel(
    input_path: str,
    output_path: str,
    media_type: str,
    voiceover_path: str | None = None,
    max_seconds: int = 60,
    image_seconds: int = 8,
    original_volume_under_voice: float = 0.2,
) -> str:
    """Render a 1080x1920, 30fps, H.264/AAC MP4 (Instagram Reels spec).
    No music is added: the creator picks a trending sound inside Instagram.
    With a voiceover, the clip's own audio (if any) is lowered underneath it."""
    if media_type == "video":
        info = probe(input_path)
        duration = min(info["duration"] or max_seconds, max_seconds)
        has_audio = info["has_audio"]
    else:
        duration, has_audio = float(image_seconds), False

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if media_type == "image":
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{duration}", "-i", input_path]
    else:
        cmd += ["-t", f"{duration}", "-i", input_path]

    if voiceover_path:
        cmd += ["-i", voiceover_path]
    elif not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]

    # Blurred-background fill so any aspect ratio becomes a clean 9:16 frame.
    v = (
        f"[0:v]split=2[bg][fg];"
        f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=25:5[bgb];"
        f"[fg]scale={W}:{H}:force_original_aspect_ratio=decrease[fgs];"
        f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2"
    )
    if media_type == "image":  # gentle Ken Burns zoom so a still feels alive
        v += (
            f",scale=2160:3840,zoompan=z='min(1+0.0008*on,1.15)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS}"
        )
    v += f",fps={FPS},format=yuv420p[v]"

    fade = f"afade=t=out:st={max(duration - 1.0, 0):.2f}:d=1.0"
    vo = "adelay=300|300,aresample=44100,aformat=channel_layouts=stereo"  # tiny lead-in, then match formats
    if voiceover_path and has_audio:
        # amix halves each input, so scale back up; the limiter prevents clipping
        a = (
            f"[1:a]{vo}[vo];[0:a]aresample=44100,aformat=channel_layouts=stereo,volume={original_volume_under_voice}[o];"
            f"[vo][o]amix=inputs=2:duration=longest:dropout_transition=0,volume=2,alimiter=limit=0.95,"
            f"apad,atrim=0:{duration:.2f},{fade}[a]"
        )
    elif voiceover_path:
        a = f"[1:a]{vo},apad,atrim=0:{duration:.2f},{fade}[a]"
    elif has_audio:
        a = "[0:a]anull[a]"
    else:
        a = "[1:a]anull[a]"

    cmd += [
        "-filter_complex", f"{v};{a}", "-map", "[v]", "-map", "[a]",
        "-t", f"{duration}", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-r", str(FPS), "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
        "-map_metadata", "-1", "-movflags", "+faststart", output_path,
    ]
    run(cmd)
    return output_path


def make_cover(reel_path: str, out_path: str, at_seconds: float = 1.0) -> str:
    """JPEG cover frame (1080x1920) taken from the finished reel."""
    dur = probe(reel_path)["duration"] or 1
    t = min(at_seconds, max(dur - 0.1, 0))
    run([
        "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", reel_path,
        "-frames:v", "1", "-q:v", "2", out_path,
    ])
    return out_path
