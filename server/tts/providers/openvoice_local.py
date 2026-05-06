from __future__ import annotations

import os
from pathlib import Path

from clone_server.providers.tts import (
    ensure_local_tts_models,
    local_sentence_mp3_bytes,
    model_lock,
    normalize_for_zh_tts,
)
from server.tts.base import TTSProvider


class OpenVoiceLocalTTSProvider(TTSProvider):
    def __init__(self, reference: str, tau: float, speed: float) -> None:
        self.reference = Path(reference).expanduser().resolve()
        self.tau = float(tau)
        self.speed = float(speed)
        # Keep existing default behavior unless user overrides.
        os.environ.setdefault("TTS_REF_PREPROCESS", "none")

    def prewarm(self) -> tuple[bool, str | None]:
        if not self.reference.exists():
            return False, f"reference_not_found: {self.reference}"
        try:
            with model_lock:
                ensure_local_tts_models(self.reference)
            return True, "ok"
        except Exception as e:
            return False, str(e)

    def synthesize_sentence_mp3(self, sentence: str) -> bytes:
        sentence = (sentence or "").strip()
        if not sentence:
            return b""
        if not self.reference.exists():
            raise RuntimeError(f"tts reference not found: {self.reference}")
        with model_lock:
            ensure_local_tts_models(self.reference)
            norm = normalize_for_zh_tts(sentence)
            if not norm:
                return b""
            return local_sentence_mp3_bytes(norm, tau=self.tau, speed=self.speed)
