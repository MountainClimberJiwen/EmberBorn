from __future__ import annotations

import json
import os
import threading
from typing import Generator

import requests

DEFAULT_CONFIG = {
    "baseUrl": "https://ark.cn-beijing.volces.com/api/v3",
    "apiKey": "",
    "api": "openai-completions",
    "model": "doubao-seed-2-0-mini-260215",
}

_LOCAL = threading.local()


def _session() -> requests.Session:
    sess = getattr(_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _LOCAL.session = sess
    return sess


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _cfg() -> dict[str, str | int | float]:
    return {
        "baseUrl": os.environ.get("DOUBAO_BASE_URL", "").strip() or DEFAULT_CONFIG["baseUrl"],
        "apiKey": os.environ.get("DOUBAO_API_KEY", "").strip() or DEFAULT_CONFIG["apiKey"],
        "api": os.environ.get("DOUBAO_API", "").strip() or DEFAULT_CONFIG["api"],
        "model": os.environ.get("DOUBAO_MODEL", "").strip() or DEFAULT_CONFIG["model"],
        "temperature": _env_float("DOUBAO_TEMPERATURE", 0.25),
        "maxTokens": _env_int("DOUBAO_MAX_TOKENS", 120),
        "connectTimeout": _env_float("DOUBAO_CONNECT_TIMEOUT", 5.0),
        "readTimeout": _env_float("DOUBAO_TIMEOUT", 60.0),
    }


def _headers(api_key: str) -> dict[str, str]:
    if not api_key:
        raise RuntimeError("DOUBAO_API_KEY is required")
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }


def _body(cfg: dict[str, str | int | float], user_text: str, system_prompt: str, stream: bool) -> dict:
    body = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "stream": stream,
        "temperature": cfg["temperature"],
    }
    max_tokens = int(cfg.get("maxTokens") or 0)
    if max_tokens > 0:
        body["max_tokens"] = max_tokens
    return body


def _json_response(resp: requests.Response) -> dict:
    return json.loads(resp.content.decode("utf-8", errors="replace"))


def _iter_utf8_lines(resp: requests.Response):
    for raw in resp.iter_lines(decode_unicode=False):
        if not raw:
            continue
        if isinstance(raw, bytes):
            yield raw.decode("utf-8", errors="ignore").strip()
        else:
            yield str(raw).strip()


def chat_completion(user_text: str, system_prompt: str = "你是简洁中文助手。") -> str:
    user_text = (user_text or "").strip()
    if not user_text:
        return ""

    cfg = _cfg()
    if cfg["api"] != "openai-completions":
        raise RuntimeError(f"unsupported doubao api mode: {cfg['api']}")

    resp = _session().post(
        f"{str(cfg['baseUrl']).rstrip('/')}/chat/completions",
        headers=_headers(str(cfg["apiKey"])),
        json=_body(cfg, user_text, system_prompt, stream=False),
        timeout=(float(cfg["connectTimeout"]), float(cfg["readTimeout"])),
    )
    resp.raise_for_status()
    ret = _json_response(resp)
    return ((((ret.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()


def chat_completion_stream(user_text: str, system_prompt: str = "你是简洁中文助手。") -> Generator[str, None, None]:
    user_text = (user_text or "").strip()
    if not user_text:
        return

    cfg = _cfg()
    if cfg["api"] != "openai-completions":
        raise RuntimeError(f"unsupported doubao api mode: {cfg['api']}")

    resp = _session().post(
        f"{str(cfg['baseUrl']).rstrip('/')}/chat/completions",
        headers=_headers(str(cfg["apiKey"])),
        json=_body(cfg, user_text, system_prompt, stream=True),
        stream=True,
        timeout=(float(cfg["connectTimeout"]), float(cfg["readTimeout"])),
    )
    resp.raise_for_status()
    try:
        for line in _iter_utf8_lines(resp):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                item = json.loads(data)
            except Exception:
                continue
            choices = item.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content", "")
            if delta:
                yield delta
    finally:
        resp.close()
