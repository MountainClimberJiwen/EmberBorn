from __future__ import annotations

import os

from server.tts.base import TTSProvider
from server.tts.providers.gpt_sovits_api import GPTSoVITSAPITTSProvider
from server.tts.providers.openvoice_local import OpenVoiceLocalTTSProvider


def create_tts_provider(
    method: str,
    reference: str,
    tau: float,
    speed: float,
) -> TTSProvider:
    m = (method or "openvoice_local").strip().lower()
    if m in {"openvoice_local", "openvoice", "local"}:
        return OpenVoiceLocalTTSProvider(reference=reference, tau=tau, speed=speed)
    if m in {"doubao_tts", "doubao", "volc_tts", "seed_tts"}:
        from server.tts.doubao_tts import DoubaoTTSProvider

        return DoubaoTTSProvider.from_env()
    if m in {"gpt_sovits", "gpt-sovits", "gsv_api"}:
        return GPTSoVITSAPITTSProvider(
            api_base=os.environ.get("GPT_SOVITS_API_BASE", "http://127.0.0.1:9880"),
            reference=os.environ.get("GPT_SOVITS_REF_AUDIO", reference),
            prompt_text=os.environ.get(
                "GPT_SOVITS_PROMPT_TEXT",
                "And I was wondering if you had any spare parts I could have.",
            ).strip(),
            prompt_lang=os.environ.get("GPT_SOVITS_PROMPT_LANG", "en"),
            text_lang=os.environ.get("GPT_SOVITS_TEXT_LANG", "zh"),
            text_split_method=os.environ.get("GPT_SOVITS_TEXT_SPLIT", "cut0"),
            speed_factor=float(os.environ.get("GPT_SOVITS_SPEED_FACTOR", "1.0")),
        )
    raise RuntimeError(f"unsupported_tts_method: {method}")
