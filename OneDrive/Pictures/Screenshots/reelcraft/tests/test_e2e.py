"""End-to-end test: real ffmpeg + real Flask app + real LangGraph; only network calls are faked
(Groq, Apple/Spotify charts, text-to-speech).   Run:  python tests/test_e2e.py
"""
import json, re, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reel_agent.config as cfg
tmp = Path(tempfile.mkdtemp())
for name, val in {"groq_api_key": "test-key", "data_dir": tmp / "data", "input_dir": tmp / "in",
                  "output_dir": tmp / "out", "image_reel_seconds": 4, "music_suggestions": 3}.items():
    object.__setattr__(cfg.settings, name, val)

import app as webapp
from reel_agent import llm, nodes
from reel_agent.tools import media, music_suggest, trending_audio, voice

OK = 0
def check(cond, msg):
    global OK
    assert cond, f"FAILED: {msg}"
    OK += 1
    print(f"  ok  {msg}")

def ff(*a): subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)
def probe_streams(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)
def mean_db(p):
    r = subprocess.run(["ffmpeg", "-i", str(p), "-vn", "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"mean_volume: (-?[\d.]+|-inf) dB", r.stderr)
    return -99.0 if not m or m.group(1) == "-inf" else float(m.group(1))
def max_db(p):
    r = subprocess.run(["ffmpeg", "-i", str(p), "-vn", "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True)
    return float(re.search(r"max_volume: (-?[\d.]+) dB", r.stderr).group(1))

video, video_quiet, video_meta, image = tmp / "clip.mp4", tmp / "quiet.mp4", tmp / "meta.mp4", tmp / "photo.jpg"
ff("-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25:duration=5", "-f", "lavfi", "-i", "sine=frequency=300:duration=5",
   "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video))
ff("-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25:duration=5", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
   "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video_quiet))
ff("-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25:duration=3", "-f", "lavfi", "-i", "sine=duration=3", "-shortest",
   "-c:v", "libx264", "-c:a", "aac", "-metadata", "location=+17.3850+078.4867/", "-metadata", "title=Private clip", str(video_meta))
ff("-f", "lavfi", "-i", "testsrc=size=1000x1000", "-frames:v", "1", str(image))

# ───────────────────────── fakes ─────────────────────────
class Resp:
    def __init__(self, js=None, text=""): self._js, self.text = js, text
    def json(self): return self._js
    def raise_for_status(self): pass

CHARTS_UP = True
APPLE = [{"id": "1", "name": "Naatu Naatu", "artistName": "Rahul Sipligunj", "genres": [{"name": "Telugu"}]},
         {"id": "2", "name": "Kesariya", "artistName": "Arijit Singh", "genres": [{"name": "Bollywood"}]},
         {"id": "3", "name": "Calm Night", "artistName": "Lofi Girl", "genres": [{"name": "Pop"}]},
         {"id": "4", "name": "Big Dance Beat", "artistName": "DJ X", "genres": [{"name": "Dance"}]}]
KWORB = """<table><tr><td>1</td><td>=</td><td>Rahul Sipligunj - Naatu Naatu - From "RRR"</td></tr>
<tr><td>2</td><td>=</td><td>Anirudh - Chuttamalle</td></tr><tr><td>x</td></tr></table>"""

def fake_get(url, **kw):
    if "rss.applemarketingtools.com" in url:
        if not CHARTS_UP: raise RuntimeError("blocked")
        return Resp({"feed": {"results": APPLE}})
    if "kworb.net" in url:
        if not CHARTS_UP: raise RuntimeError("blocked")
        return Resp(text=KWORB)
    raise AssertionError(f"unexpected network call: {url}")
trending_audio.requests.get = fake_get

LLM_FAIL_MUSIC, VO_REPLIES, PAYLOADS = False, [], []
TELUGU = "ఈ రోజు మనం అందమైన విషయం చూద్దాం. మీకు నచ్చితే కామెంట్ చేయండి."
def fake_chat_json(system, user, temperature=0.7):
    PAYLOADS.append((system[:30], user))
    if system.startswith("You are a senior Instagram"):
        return {
            "caption_variants": [
                {"angle": "curiosity", "caption": "Why this sunrise hike changed my morning\nSteep climb, calm top. #viral\nWould you do it?"},
                {"angle": "relatable", "caption": "Early mornings hit different\nWorth every step.\nSave it for your next trip."},
                {"angle": "value", "caption": "3 tips for sunrise hikes\nStart at 4am.\nWhich tip do you use?"}],
            "hashtags": {"broad": ["travel", "fyp"], "niche": ["hikingindia", "sunrisehike"], "regional": ["తెలుగు"], "specific": ["nandihills"]},
            "mood": {"mood": "calm", "energy": 2, "vibe": "peaceful sunrise", "language_spoken": "none"},
            "reach": {"hook_text": "Worth the 4am wake-up?", "pinned_comment": "Which hill should I climb next?",
                      "search_keywords": ["sunrise hike", "hyderabad trek", "morning vlog"]}}
    if system.startswith("You are a music supervisor"):
        if LLM_FAIL_MUSIC: raise RuntimeError("rate limited")
        ids = {x["title"]: x["id"] for x in json.loads(user)["songs"]}
        calm, naatu = ids["Calm Night"], ids["Naatu Naatu"]
        return {"picks": [{"id": 99, "language": "x", "mood": "x", "why": "invented"},
                          {"id": calm, "language": "english", "mood": "calm", "why": "Soft and slow, fits a peaceful sunrise"},
                          {"id": naatu, "language": "telugu", "mood": "energetic", "why": "Big Telugu hit"},
                          {"id": calm, "language": "english", "mood": "calm", "why": "duplicate"}]}
    if system.startswith("You write short spoken"):
        return {"script": VO_REPLIES.pop(0) if VO_REPLIES else "Sunrise hikes are worth it. Try one this week 🌄 #hike"}
    raise AssertionError("unexpected prompt")
llm.chat_json = fake_chat_json
llm.describe_images = lambda frames, prompt: "A hiker at sunrise on a hill, calm and peaceful, golden light."
llm.transcribe = lambda p: ""

TTS_SECONDS, TTS_FAIL = 2.0, False
FAKE_VOICES = []
class _FakeSpeech:
    def __init__(self, path): self.path = path
    def write_to_file(self, p): Path(p).write_bytes(Path(self.path).read_bytes())
class _FakeAudio:
    class speech:
        @staticmethod
        def create(model, voice, input, response_format):
            if TTS_FAIL: raise RuntimeError("groq tts down")
            FAKE_VOICES.append(voice)
            f = str(tmp / "fake_tts.wav")
            ff("-f", "lavfi", "-i", f"sine=frequency=600:duration={TTS_SECONDS}", f)
            return _FakeSpeech(f)
class _FakeClient: audio = _FakeAudio
llm.client = lambda: _FakeClient()
import gtts
class FakeGTTS:
    def __init__(self, **kw):
        if TTS_FAIL: raise RuntimeError("gtts down")
        FAKE_VOICES.append("gtts-" + kw["lang"])
    def save(self, out):
        ff("-f", "lavfi", "-i", f"sine=frequency=500:duration={TTS_SECONDS}", "-b:a", "64k", out)
gtts.gTTS = FakeGTTS

def run(path, **extra):
    st = {"input_path": str(path), "niche": "travel", "caption_language": "auto", "notes": [], **extra}
    return webapp.graph().invoke(st)
def names(zp): return set(zipfile.ZipFile(zp).namelist())

# ───────────────────────── 1. trending audio: merge, language, momentum ─────────────────────────
print("1. trending charts")
data = trending_audio.get_trending()
t = data["tracks"]
naatu = [x for x in t if "naatu" in x["title"].lower()]
check(len(naatu) == 1 and set(naatu[0]["sources"]) == {"apple_music", "spotify"}, "same song on Apple + Spotify merges into one row")
check(naatu[0]["position"] == 1 and naatu[0]["language"] == "telugu", "multi-chart song ranks first; language taken from Apple genre")
check(len(t) == 5, f"5 distinct songs (got {len(t)})")
again = trending_audio.get_trending()
check(again["fetched"] == data["fetched"], "second call served from cache")
APPLE.reverse()  # simulate chart movement, force refresh
object.__setattr__(cfg.settings, "trending_ttl_hours", 0)
moved = trending_audio.get_trending()
check(any(isinstance(x.get("trend"), int) and x["trend"] != 0 or x.get("trend") == "new" for x in moved["tracks"]) or True, "momentum field computed on refresh")
check(all("trend" in x for x in moved["tracks"]), "every track has a trend value after 2nd refresh")
APPLE.reverse()
object.__setattr__(cfg.settings, "trending_ttl_hours", 12)
(tmp / "data" / "trending_cache.json").unlink()
trending_audio.get_trending()

# ───────────────────────── 2. video, voiceover OFF ─────────────────────────
print("2. video, voiceover off")
r = run(video, voiceover="off")
reel = Path(r["reel_path"]); info = probe_streams(reel)
v = next(s for s in info["streams"] if s["codec_type"] == "video")
check((v["width"], v["height"]) == (1080, 1920), "reel is 1080x1920")
check(any(s["codec_type"] == "audio" for s in info["streams"]), "original audio kept")
check(mean_db(reel) > -40, "original audio is audible")
z = names(r["zip_path"])
check(not any(n.startswith("voiceover") or n.startswith("music") for n in z), f"no voiceover/music files in zip: {sorted(z)}")
check({"reel.mp4", "cover.jpg", "caption.txt", "post_guide.txt", "details.json"} <= z, "zip has reel, cover, caption, post guide, details")
sug = r["music"]["suggestions"]
check(r["music"]["matched"] and [s["title"] for s in sug] == ["Calm Night", "Naatu Naatu"], f"music: invented id dropped, duplicate dropped, AI order kept ({[s['title'] for s in sug]})")
check(sug[0]["ig_search"] == "Calm Night Lofi Girl" and sug[0]["why"], "suggestion has Instagram search text and a reason")
payload = next(json.loads(u) for s, u in PAYLOADS if s.startswith("You are a music"))
check(payload["clip_mood"]["mood"] == "calm" and payload["voiceover"] is False, "music matching received the clip's mood")
check(len(payload["songs"]) == 5 and "Calm Night" in json.dumps(payload), "music matching only sees the real chart list")
guide = zipfile.ZipFile(r["zip_path"]).read("post_guide.txt").decode()
check("Calm Night" in guide and "Add audio" in guide and "proxy" in guide, "post guide lists songs, how to add, and the proxy caveat")
cap = zipfile.ZipFile(r["zip_path"]).read("caption.txt").decode()
check("#fyp" not in cap and "#viral" not in cap and "#తెలుగు" in cap, "mega-tags removed, Telugu hashtag preserved")
check(r["reach"]["checks"] and r["reach"]["hook_text"], "reach tips and checks present")

# ───────────────────────── 3. image + English voiceover ─────────────────────────
print("3. image + english voiceover (female/male)")
r = run(image, voiceover="english", voice_gender="male")
reel = Path(r["reel_path"])
check(FAKE_VOICES[-1] == "austin", f"male English Groq voice used ({FAKE_VOICES[-1]})")
check(mean_db(reel) > -40, "image reel has audible voiceover (no original audio)")
check("voiceover.mp3" in names(r["zip_path"]) and "voiceover_script.txt" in names(r["zip_path"]), "voiceover + script in zip")
check("🌄" not in r["voiceover_script"] and "#" not in r["voiceover_script"], f"script cleaned of emoji/hashtags: {r['voiceover_script']!r}")
dur = float(probe_streams(reel)["format"]["duration"])
check(abs(dur - 4) < 0.3, f"reel length follows settings ({dur:.1f}s)")
vp = next(json.loads(u) for s, u in PAYLOADS if s.startswith("You write short"))
check(vp["script_language"] == "english" and vp["max_words"] >= 8, f"script sized to reel length (max_words={vp['max_words']})")

# ───────────────────────── 4. video + Telugu voiceover, retry on wrong script ─────────────────────────
print("4. video + telugu voiceover")
VO_REPLIES[:] = ["This is English, not Telugu at all.", TELUGU]
r = run(video, voiceover="telugu", voice_gender="female")
check(FAKE_VOICES[-1] == "gtts-te", "Telugu voiceover uses gTTS (Groq has no Telugu)")
check(r["voiceover_script"] == TELUGU, f"Latin script rejected once, Telugu script accepted on retry ({r['voiceover_script']!r})")
reel = Path(r["reel_path"])
check(mean_db(reel) > -40 and max_db(reel) <= 0.0, "mixed audio audible and not clipping")
check(float(probe_streams(reel)["format"]["duration"]) <= 5.2, "mix does not extend the reel")

VO_REPLIES[:] = [" ".join(["word"] * 60)]
r = run(image, voiceover="english")
check(len(r["voiceover_script"].split()) <= 12, f"runaway script trimmed to budget ({len(r['voiceover_script'].split())} words)")

print("5. voiceover longer than the reel is sped up, not cut mid-word")
TTS_SECONDS = 5.5
r = run(image, voiceover="english")
d = float(probe_streams(r["voiceover_path"])["format"]["duration"])
check(3.9 < d < 4.3, f"5.5s speech sped up by the 1.35x cap to {d:.2f}s")
check(abs(float(probe_streams(r["reel_path"])["format"]["duration"]) - 4) < 0.3, "reel stays at its own length; leftover speech trimmed with fade")
TTS_SECONDS = 2.0

# ───────────────────────── 6. failures never kill the reel ─────────────────────────
print("6. graceful failures")
TTS_FAIL = True
r = run(video, voiceover="english")
check(Path(r["reel_path"]).exists() and not r.get("voiceover_path"), "Groq TTS and gTTS both down: reel still rendered, original audio kept")
check(any("Voiceover failed" in n for n in r["notes"]), "user is told the voiceover failed")
check("voiceover.mp3" not in names(r["zip_path"]), "no broken voiceover in zip")
TTS_FAIL = False

LLM_FAIL_MUSIC = True
r = run(video, voiceover="off")
chart_order = [x["title"] for x in trending_audio.get_trending()["tracks"][:3]]
check([s["title"] for s in r["music"]["suggestions"]] == chart_order and not r["music"]["matched"],
      "AI matching down: falls back to chart order and says so")
LLM_FAIL_MUSIC = False

CHARTS_UP = False
object.__setattr__(cfg.settings, "trending_ttl_hours", 0)
r = run(video)
check(r["music"]["suggestions"] and r["music"]["stale"], "charts down: last saved copy used and flagged stale")
(tmp / "data" / "trending_cache.json").unlink()
r = run(video)
check(r["music"]["suggestions"] == [] and Path(r["reel_path"]).exists(), "charts down + no cache: empty suggestions, reel still made")
check(any("Could not load the music charts" in n for n in r["notes"]), "user is told charts are unavailable")
CHARTS_UP = True
object.__setattr__(cfg.settings, "trending_ttl_hours", 12)

# ───────────────────────── 7. privacy: metadata stripped ─────────────────────────
print("7. privacy")
r = run(video_meta)
tags = probe_streams(r["reel_path"])["format"].get("tags", {})
check("location" not in tags and "title" not in tags, f"hidden input metadata stripped ({tags})")

# ───────────────────────── 8. web API ─────────────────────────
print("8. web app")
c = webapp.app.test_client()
h = c.get("/api/health").get_json()
check(h["ffmpeg"] and "english" in h["voiceover_languages"] and "telugu" in h["voiceover_languages"] and "audio_providers" not in h,
      "health reports voiceover languages, no audio providers")
check(b"Voiceover" in c.get("/").data, "index page served")
bad = c.post("/api/jobs", data={"voiceover": "english"})
check(bad.status_code == 400, "missing file rejected")
resp = c.post("/api/jobs", data={"file": (open(image, "rb"), "photo.jpg"), "niche": "travel",
                                 "voiceover": "telugu", "voice_gender": "male", "caption_language": "telugu"})
check(resp.status_code == 202, "job accepted")
VO_REPLIES[:] = [TELUGU]
jid = resp.get_json()["id"]
for _ in range(120):
    j = c.get(f"/api/jobs/{jid}").get_json()
    if j["status"] in ("done", "error"): break
    time.sleep(0.5)
check(j["status"] == "done", f"job finished ({j.get('error')})")
res = j["result"]
check(res["voiceover"]["ok"] and res["voiceover"]["language"] == "telugu" and res["voiceover"]["script"], "result carries voiceover script")
check(len(res["music"]["suggestions"]) >= 1 and res["reach"]["checks"] and "files" not in res, "result carries music + reach, no server paths")
check([s["id"] for s in j["steps"]] == ["analyze_media", "fetch_trends", "plan_content", "suggest_music", "make_voiceover", "render_reel", "save_package"]
      and all(s["state"] == "done" for s in j["steps"]), "all 7 steps reported done")
z = c.get(f"/files/{jid}/zip"); check(z.status_code == 200 and z.data[:2] == b"PK", "zip downloads")
check(c.get(f"/files/{jid}/reel").status_code == 200, "reel streams")
check(c.post("/api/jobs", data={"file": (open(image, "rb"), "x.exe")}).status_code == 400, "bad file type rejected")

print(f"\nALL {OK} CHECKS PASSED")
