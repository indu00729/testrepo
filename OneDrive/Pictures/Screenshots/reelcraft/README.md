# ReelCraft

Upload a photo or video and get an Instagram-ready **1080x1920 reel**, three caption options, small-account hashtags,
reach tips, **trending music suggestions that fit your clip's mood**, and an **optional English or Telugu voiceover**.

```
analyze_media -> fetch_trends -> plan_content -> suggest_music -> make_voiceover -> render_reel -> save_package
 (Groq vision    (YouTube /      (Groq text:      (India charts +   (Groq script +    (ffmpeg,       (zip: reel, cover,
  + Whisper)      Google Trends)  caption, tags,   Groq picks by     Groq/gTTS TTS, only    voiceover      caption, post guide)
                                  mood, reach)     mood)             if you choose)    mixed in)
```

## Run it

```bash
# 1. install ffmpeg:  sudo apt install ffmpeg | brew install ffmpeg | winget install ffmpeg
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # put your free Groq key in it: https://console.groq.com/keys
python app.py               # opens http://127.0.0.1:8000
```

CLI: `python main.py input/clip.mp4 --niche fitness --voiceover telugu --voice male`
Tests: `python tests/test_e2e.py`

## What changed from v2

- **Removed:** finding, downloading and mixing audio (iTunes / Openverse / local library, `AUDIO_PROVIDERS`, `assets/audio`).
- **Added: music suggestions.** The app reads India's current charts (Apple Music + Spotify, plus YouTube if you add a key),
  merges duplicates, tracks who is climbing, and caches the result for 12 hours. Groq then picks the songs from that list that fit
  your clip's **mood and energy** (and your language, and a calmer vibe if you chose a voiceover). It can only choose real chart songs;
  invented ones are dropped. You get title, artist, why it fits, trend, and the exact text to search in Instagram.
- **Added: voiceover choice** - No voiceover / English / Telugu, and a female or male voice. Groq writes a short script from your
  clip (sized to the reel length, only facts from your clip), then free TTS reads it. Your clip's own sound is lowered to 20% underneath.
- **Added: reach tips** - on-screen hook text for the first 2 seconds, a pinned first comment, searchable keywords, simple checks
  (length, hook length, hashtag count), and a short "before you post" list. All of it is in `post_guide.txt`.

## Everything is free

| Part | What | Cost |
|---|---|---|
| Vision, captions, music matching, voiceover script | Groq free tier (models set in `.env`) | free, rate-limited per model |
| Speech-to-text (reads speech in your clip) | Groq Whisper | free tier |
| Voiceover audio | English: Groq Orpheus TTS (needs one-time terms acceptance in the Groq console), fallback `gTTS`. Telugu: `gTTS` (Groq has no Telugu voice) | Groq free tier / free, no key |
| Charts | Apple Music RSS, kworb.net (Spotify), YouTube API (optional) | free |
| Rendering | ffmpeg on your computer | free |

Groq's free tier has per-minute token limits, so the app keeps its prompts small. If you hit a rate limit, wait a minute and retry.
Check the model names in `.env` against https://console.groq.com/docs/models; they change over time.

## Honest limits

- **Nobody can guarantee reach.** This app removes common mistakes (mega-hashtags, weak hooks, silent unexplained clips) and makes
  posting faster; it cannot make Instagram show your reel.
- **Instagram has no public trending-audio list.** Chart songs are a proxy. Add the sound inside Instagram (Add audio > search >
  pick a version with the trending arrow) so it is licensed and Instagram can credit it. Keep it quiet if you have a voiceover.
- **The two free TTS engines are unofficial.** If both are down the reel is still made with its original audio, and the app says so.
  Telugu voices are good but not perfect on English words, so the Telugu script is written fully in Telugu script.
- **kworb.net is scraped.** If its page layout changes, the Spotify part stops working (the other charts still do). The fix is in
  `reel_agent/tools/trending_audio.py` -> `spotify_kworb`.
- Tested here with real ffmpeg, Flask and LangGraph, with Groq, the charts and TTS faked. **Live calls to those services were not
  exercised**, so run one real reel first.

## Package contents (`reelcraft_<name>_<time>.zip`)

`reel.mp4` (voiceover mixed in if chosen, never music) - `cover.jpg` - `caption.txt` - `post_guide.txt` - `details.json`
- `voiceover.mp3` + `voiceover_script.txt` (only if you chose a voiceover). The reel's hidden metadata (GPS, device, title) is stripped.

## Layout
```
app.py                          web app (Flask)        templates/index.html   the UI
main.py                         CLI                    tests/test_e2e.py      end-to-end test
reel_agent/graph.py             pipeline order         reel_agent/nodes.py    each step
reel_agent/llm.py               Groq wrappers          reel_agent/tools/      media (ffmpeg), voice (TTS),
                                                                              trending_audio, music_suggest, trends
```
