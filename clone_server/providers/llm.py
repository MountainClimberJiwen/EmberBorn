import json
import urllib.error
import urllib.request
from typing import Iterable


def ollama_chat_delta_iter(messages: list[dict], model: str, host: str):
    payload = {"model": model, "messages": messages, "stream": True}
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip() if raw else ""
                if not line:
                    continue
                item = json.loads(line)
                delta = (item.get("message") or {}).get("content", "")
                if delta:
                    yield delta
                if item.get("done"):
                    break
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to connect Ollama chat at {host}. ({e})") from e


def external_chat_delta_iter(messages: list[dict], model: str, host: str, api_key: str):
    if not host:
        raise RuntimeError("external_llm_host_missing")
    if not model:
        raise RuntimeError("external_llm_model_missing")

    payload = {"model": model, "messages": messages, "stream": True, "temperature": 0.6}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{host.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip() if raw else ""
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                item = json.loads(data)
                choices = item.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content", "")
                if delta:
                    yield delta
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to connect external LLM at {host} with model '{model}'. ({e})") from e


def make_llm_delta_iter(messages: list[dict], provider: str, model: str, host: str, api_key: str) -> Iterable[str]:
    p = (provider or "").lower()
    if p == "ollama":
        return ollama_chat_delta_iter(messages=messages, model=model, host=host)
    if p in ("external", "openai_compatible"):
        return external_chat_delta_iter(messages=messages, model=model, host=host, api_key=api_key)
    raise RuntimeError(f"unsupported_llm_provider: {p}")
