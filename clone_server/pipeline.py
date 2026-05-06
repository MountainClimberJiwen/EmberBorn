import asyncio
import base64
import random
import re
import time
from typing import Iterable

from fastapi import WebSocket

from .providers import (
    ensure_local_tts_models,
    make_llm_delta_iter,
    model_lock,
    normalize_for_zh_tts,
    slice_audio_head,
    stt_transcribe,
    tts_sentence_mp3_bytes,
    write_audio_b64_to_file,
)
from .config import SENTENCE_END_RE
from .schemas import CloneRequest, SessionState
from .state import append_history, build_chat_messages

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")


def text_delta_iter(text: str, chunk_size: int = 4, delay_s: float = 0.08):
    i = 0
    while i < len(text):
        nxt = text[i : i + chunk_size]
        yield nxt
        i += chunk_size
        if delay_s > 0:
            time.sleep(delay_s)


def paced_chunks(text: str, min_chars: int = 1, max_chars: int = 4):
    i = 0
    n = len(text)
    while i < n:
        step = random.randint(min_chars, max_chars)
        yield text[i : i + step]
        i += step


def split_sentence(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text or "") if p.strip()]
    return parts or ([text] if text else [])


def pop_completed_sentences(buffer: str):
    parts = split_sentence(buffer)
    if not parts:
        return [], buffer
    completed = [seg.strip() for seg in parts[:-1] if seg.strip()]
    tail = parts[-1]
    if SENTENCE_END_RE.search(tail):
        s = tail.strip()
        if s:
            completed.append(s)
        tail = ""
    return completed, tail


async def stage_prepare_tts_models(websocket: WebSocket, c: CloneRequest) -> None:
    await websocket.send_json({"type": "tts.loading", "provider": c.tts.provider})
    await websocket.send_json({"type": "model.loading"})
    if c.tts.provider == "local":
        with model_lock:
            await asyncio.to_thread(ensure_local_tts_models, c.reference)
    await websocket.send_json({"type": "tts.ready", "provider": c.tts.provider})
    await websocket.send_json({"type": "model.ready"})


async def stage_stt_if_needed(websocket: WebSocket, c: CloneRequest) -> tuple[str, str]:
    text = c.text
    prompt = c.prompt
    if not c.input_audio_b64:
        return text, prompt

    text = ""
    prompt = ""
    audio_path = None
    try:
        audio_path = await asyncio.to_thread(write_audio_b64_to_file, c.input_audio_b64, c.input_audio_format)
        await websocket.send_json({"type": "stt.start"})
        head = await asyncio.to_thread(slice_audio_head, audio_path, 3.0)
        try:
            text = await asyncio.to_thread(stt_transcribe, head, c.stt, "zh", True)
            await websocket.send_json({"type": "stt.partial", "text": text})
        finally:
            try:
                head.unlink(missing_ok=True)
            except Exception:
                pass

        try:
            full_text = await asyncio.to_thread(stt_transcribe, audio_path, c.stt, "zh", False)
            if full_text and full_text != text:
                await websocket.send_json({"type": "stt.result", "text": full_text})
        except Exception:
            pass

        if c.voice_use_llm:
            prompt = text
            text = ""
    finally:
        if audio_path is not None:
            try:
                audio_path.unlink(missing_ok=True)
            except Exception:
                pass
    return text, prompt


def resolve_text_delta_iter(session: SessionState, c: CloneRequest, text: str, prompt: str) -> tuple[Iterable[str], bool]:
    use_llm = bool(prompt and not c.input_audio_b64) or bool(prompt and c.input_audio_b64 and c.voice_use_llm)
    if not use_llm:
        return text_delta_iter(text, chunk_size=c.chunk_chars, delay_s=c.delay_ms / 1000.0), False

    append_history(session, "user", prompt)
    messages = build_chat_messages(session, prompt)
    return make_llm_delta_iter(messages, c.llm.provider, c.llm.model, c.llm.host, c.llm.api_key), True


async def stage_stream_text_and_tts(websocket: WebSocket, c: CloneRequest, delta_iter: Iterable[str]) -> tuple[str, int]:
    seq_text = 0
    seq_audio = 0
    buffer = ""
    full_text = ""

    for raw_delta in delta_iter:
        for delta in paced_chunks(raw_delta, min_chars=1, max_chars=max(1, min(4, c.chunk_chars))):
            seq_text += 1
            full_text += delta
            buffer += delta
            await websocket.send_json({"type": "text.delta", "seq": seq_text, "text": delta})

            ready, buffer = pop_completed_sentences(buffer)
            for sentence in ready:
                seq_audio += 1
                await websocket.send_json({"type": "text.sentence", "seq": seq_audio, "text": sentence})
                if c.tts.provider == "local":
                    with model_lock:
                        mp3_chunk = await asyncio.to_thread(tts_sentence_mp3_bytes, normalize_for_zh_tts(sentence), c)
                else:
                    mp3_chunk = await asyncio.to_thread(tts_sentence_mp3_bytes, normalize_for_zh_tts(sentence), c)
                await websocket.send_json(
                    {
                        "type": "audio.chunk",
                        "seq": seq_audio,
                        "format": "mp3",
                        "data": base64.b64encode(mp3_chunk).decode("ascii"),
                    }
                )
            if c.typing_delay_ms > 0:
                await asyncio.sleep(c.typing_delay_ms / 1000.0)

    tail = buffer.strip()
    if tail:
        seq_audio += 1
        await websocket.send_json({"type": "text.sentence", "seq": seq_audio, "text": tail})
        if c.tts.provider == "local":
            with model_lock:
                mp3_chunk = await asyncio.to_thread(tts_sentence_mp3_bytes, normalize_for_zh_tts(tail), c)
        else:
            mp3_chunk = await asyncio.to_thread(tts_sentence_mp3_bytes, normalize_for_zh_tts(tail), c)
        await websocket.send_json(
            {
                "type": "audio.chunk",
                "seq": seq_audio,
                "format": "mp3",
                "data": base64.b64encode(mp3_chunk).decode("ascii"),
            }
        )

    return full_text, seq_audio
