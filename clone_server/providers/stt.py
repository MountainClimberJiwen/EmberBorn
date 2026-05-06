import json
import os
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from ..schemas import STTConfig

_whisper_model = None
_whisper_model_fast = None


def _load_whisper(model_name: str):
    try:
        import whisper
    except Exception as e:
        raise RuntimeError("whisper_not_installed: pip install openai-whisper") from e
    return whisper.load_model(model_name)


def transcribe_audio_to_text(audio_path: Path, language: str = "zh", fast: bool = False) -> str:
    global _whisper_model, _whisper_model_fast
    try:
        import whisper
    except Exception as e:
        raise RuntimeError("whisper_not_installed: pip install openai-whisper") from e

    if fast:
        if _whisper_model_fast is None:
            _whisper_model_fast = _load_whisper(os.environ.get("WHISPER_MODEL_FAST", "tiny"))
        model = _whisper_model_fast
    else:
        if _whisper_model is None:
            _whisper_model = _load_whisper(os.environ.get("WHISPER_MODEL", "base"))
        model = _whisper_model

    result = model.transcribe(str(audio_path), language=language)
    text = (result.get("text") or "").strip()
    if not text:
        raise RuntimeError("stt_empty_result")
    return text


def _multipart_form_data(fields: dict[str, str], file_field: str, file_path: Path, content_type: str) -> tuple[bytes, str]:
    boundary = f"----ov-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append((v or "").encode("utf-8"))
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'.encode("utf-8"))
    chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
    chunks.append(file_path.read_bytes())
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), boundary


def external_stt_transcribe(audio_path: Path, stt: STTConfig, language: str = "zh") -> str:
    if not stt.host:
        raise RuntimeError("external_stt_host_missing")
    if not stt.model:
        raise RuntimeError("external_stt_model_missing")

    body, boundary = _multipart_form_data(
        fields={"model": stt.model, "language": language},
        file_field="file",
        file_path=audio_path,
        content_type="audio/wav",
    )
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if stt.api_key:
        headers["Authorization"] = f"Bearer {stt.api_key}"

    req = urllib.request.Request(
        f"{stt.host.rstrip('/')}/v1/audio/transcriptions",
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            item = json.loads(resp.read().decode("utf-8"))
            text = (item.get("text") or "").strip()
            if not text:
                raise RuntimeError("stt_empty_result")
            return text
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed external STT at {stt.host}. ({e})") from e


def stt_transcribe(audio_path: Path, stt: STTConfig, language: str = "zh", fast: bool = False) -> str:
    provider = (stt.provider or "local").lower()
    if provider == "local":
        return transcribe_audio_to_text(audio_path, language=language, fast=fast)
    if provider in ("external", "openai_compatible"):
        return external_stt_transcribe(audio_path, stt=stt, language=language)
    raise RuntimeError(f"unsupported_stt_provider: {provider}")
