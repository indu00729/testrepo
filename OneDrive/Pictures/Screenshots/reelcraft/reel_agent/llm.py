"""Thin wrappers around the Groq SDK (text, vision, speech-to-text).

Reasoning controls differ per model family on Groq:
  * openai/gpt-oss-*  -> reasoning_effort in {low, medium, high}  ("none" is rejected)
  * qwen/*            -> reasoning_effort in {none, default}
We pick the right one from the model name, so swapping models in .env just works.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from groq import Groq

from .config import settings

_client: Groq | None = None


def client() -> Groq:
    global _client
    if _client is None:
        if not settings.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Get a free key at https://console.groq.com/keys "
                "and put it in .env"
            )
        _client = Groq(api_key=settings.groq_api_key)
    return _client


def reasoning_params(model: str) -> dict:
    """Extra request fields that keep reasoning short/cheap for this model family."""
    m = model.lower()
    if "gpt-oss" in m:
        return {"reasoning_effort": "low", "include_reasoning": False}
    if "qwen" in m:
        return {"reasoning_effort": "none"}
    return {}


MODEL_HINT = (
    "Check the model names in .env. Groq IDs include a prefix and have no spaces, e.g. "
    "openai/gpt-oss-20b or qwen/qwen3.8-27b. Current list: https://console.groq.com/docs/models"
)


def _call(fn, **kwargs):
    try:
        return fn(**kwargs)
    except Exception as e:
        if "model_not_found" in str(e) or "does not exist" in str(e):
            raise RuntimeError(f"{e}\n\n{MODEL_HINT}") from e
        raise


def _clean(text: str | None) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _parse_json(text: str | None) -> dict:
    text = _clean(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise RuntimeError(f"Model did not return JSON: {text[:200]}")
        return json.loads(m.group(0))


def chat_json(system: str, user: str, temperature: float = 0.7) -> dict:
    model = settings.groq_text_model
    base = dict(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        # reasoning models spend part of this budget on thinking tokens
        max_completion_tokens=3000,
    )
    try:
        resp = _call(
            client().chat.completions.create, **base,
            response_format={"type": "json_object"}, extra_body=reasoning_params(model),
        )
        return _parse_json(resp.choices[0].message.content)
    except RuntimeError as e:
        if "model_not_found" in str(e) or "GROQ_API_KEY" in str(e):
            raise
        err = e
    except Exception as e:  # e.g. 400 for an unsupported option: retry in plain mode
        err = e
    print(f"  (JSON mode request failed, retrying in plain mode: {str(err)[:160]})")
    resp = _call(client().chat.completions.create, **base)
    return _parse_json(resp.choices[0].message.content)


def describe_images(image_paths: list[str], prompt: str) -> str:
    model = settings.groq_vision_model
    content: list[dict] = [{"type": "text", "text": prompt}]
    for p in image_paths[:3]:  # Groq vision models: max 3 images / request
        b64 = base64.b64encode(Path(p).read_bytes()).decode()
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )
    resp = _call(
        client().chat.completions.create,
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=0.2,
        max_completion_tokens=2000,
        extra_body=reasoning_params(model),
    )
    return _clean(resp.choices[0].message.content)


def transcribe(audio_path: str) -> str:
    with open(audio_path, "rb") as f:
        result = _call(
            client().audio.transcriptions.create,
            file=(Path(audio_path).name, f.read()),
            model=settings.groq_whisper_model,
            response_format="text",
        )
    return result if isinstance(result, str) else getattr(result, "text", "")
