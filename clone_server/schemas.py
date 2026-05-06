from dataclasses import dataclass, field
from pathlib import Path
import time

from .config import (
    DEFAULT_EXTERNAL_LLM_API_KEY,
    DEFAULT_EXTERNAL_LLM_HOST,
    DEFAULT_EXTERNAL_LLM_MODEL,
    DEFAULT_EXTERNAL_STT_API_KEY,
    DEFAULT_EXTERNAL_STT_HOST,
    DEFAULT_EXTERNAL_STT_MODEL,
    DEFAULT_EXTERNAL_TTS_API_KEY,
    DEFAULT_EXTERNAL_TTS_HOST,
    DEFAULT_EXTERNAL_TTS_MODEL,
    DEFAULT_EXTERNAL_TTS_VOICE,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_REF,
    DEFAULT_STT_PROVIDER,
    DEFAULT_TTS_PROVIDER,
)


@dataclass
class SessionState:
    session_id: str
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    history: list[dict] = field(default_factory=list)


@dataclass
class LLMConfig:
    provider: str = DEFAULT_LLM_PROVIDER
    host: str = DEFAULT_EXTERNAL_LLM_HOST
    model: str = DEFAULT_EXTERNAL_LLM_MODEL
    api_key: str = DEFAULT_EXTERNAL_LLM_API_KEY


@dataclass
class STTConfig:
    provider: str = DEFAULT_STT_PROVIDER
    host: str = DEFAULT_EXTERNAL_STT_HOST
    model: str = DEFAULT_EXTERNAL_STT_MODEL
    api_key: str = DEFAULT_EXTERNAL_STT_API_KEY


@dataclass
class TTSConfig:
    provider: str = DEFAULT_TTS_PROVIDER
    host: str = DEFAULT_EXTERNAL_TTS_HOST
    model: str = DEFAULT_EXTERNAL_TTS_MODEL
    api_key: str = DEFAULT_EXTERNAL_TTS_API_KEY
    voice: str = DEFAULT_EXTERNAL_TTS_VOICE


@dataclass
class CloneRequest:
    text: str
    prompt: str
    input_audio_b64: str
    input_audio_format: str
    session_id: str | None
    reset_session: bool
    voice_use_llm: bool
    tau: float
    speed: float
    chunk_chars: int
    delay_ms: int
    typing_delay_ms: int
    reference: Path
    llm: LLMConfig
    stt: STTConfig
    tts: TTSConfig



def parse_clone_request(req: dict) -> CloneRequest:
    llm_payload = req.get("llm") or {}
    stt_payload = req.get("stt") or {}
    tts_payload = req.get("tts") or {}

    provider = (llm_payload.get("provider") or req.get("provider") or DEFAULT_LLM_PROVIDER).strip().lower()
    host = (llm_payload.get("host") or req.get("ollama_host") or DEFAULT_OLLAMA_HOST).strip()
    model = (llm_payload.get("model") or req.get("model") or DEFAULT_OLLAMA_MODEL).strip()
    api_key = (llm_payload.get("api_key") or "").strip() or DEFAULT_EXTERNAL_LLM_API_KEY

    if provider in ("external", "openai_compatible"):
        host = (llm_payload.get("host") or DEFAULT_EXTERNAL_LLM_HOST or host).strip()
        model = (llm_payload.get("model") or DEFAULT_EXTERNAL_LLM_MODEL or model).strip()

    return CloneRequest(
        text=(req.get("text") or "").strip(),
        prompt=(req.get("prompt") or "").strip(),
        input_audio_b64=req.get("input_audio_b64") or "",
        input_audio_format=(req.get("input_audio_format") or "wav").strip(),
        session_id=(req.get("session_id") or "").strip() or None,
        reset_session=bool(req.get("reset_session", False)),
        voice_use_llm=bool(req.get("voice_use_ollama", True)),
        tau=float(req.get("tau", 0.15)),
        speed=float(req.get("speed", 0.90)),
        chunk_chars=int(req.get("chunk_chars", 4)),
        delay_ms=int(req.get("delay_ms", 80)),
        typing_delay_ms=int(req.get("typing_delay_ms", 120)),
        reference=Path(req.get("reference") or str(DEFAULT_REF)),
        llm=LLMConfig(provider=provider, host=host, model=model, api_key=api_key),
        stt=STTConfig(
            provider=(stt_payload.get("provider") or DEFAULT_STT_PROVIDER).strip().lower(),
            host=(stt_payload.get("host") or DEFAULT_EXTERNAL_STT_HOST).strip(),
            model=(stt_payload.get("model") or DEFAULT_EXTERNAL_STT_MODEL).strip(),
            api_key=(stt_payload.get("api_key") or "").strip() or DEFAULT_EXTERNAL_STT_API_KEY,
        ),
        tts=TTSConfig(
            provider=(tts_payload.get("provider") or DEFAULT_TTS_PROVIDER).strip().lower(),
            host=(tts_payload.get("host") or DEFAULT_EXTERNAL_TTS_HOST).strip(),
            model=(tts_payload.get("model") or DEFAULT_EXTERNAL_TTS_MODEL).strip(),
            api_key=(tts_payload.get("api_key") or "").strip() or DEFAULT_EXTERNAL_TTS_API_KEY,
            voice=(tts_payload.get("voice") or DEFAULT_EXTERNAL_TTS_VOICE).strip(),
        ),
    )
