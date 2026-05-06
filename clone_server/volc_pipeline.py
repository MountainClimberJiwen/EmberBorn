from __future__ import annotations

import asyncio
import gzip
import json
import struct
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import websockets

from .config import (
    OUTDIR,
    VOLC_ACCESS_KEY,
    VOLC_APP_KEY,
    VOLC_ASR_RESOURCE_ID,
    VOLC_ASR_WS_URL,
    VOLC_LLM_API_KEY,
    VOLC_LLM_BASE_URL,
    VOLC_LLM_MODEL,
    VOLC_TTS_APPID,
    VOLC_TTS_AUTHORIZATION,
    VOLC_TTS_FORMAT,
    VOLC_TTS_RESOURCE_ID,
    VOLC_TTS_VOICE_TYPE,
)

PROTOCOL_VERSION = 0b0001
HEADER_SIZE_UNITS = 0b0001
SER_JSON = 0b0001
SER_NONE = 0b0000
COMP_GZIP = 0b0001
MSG_FULL_CLIENT_REQ = 0b0001
MSG_AUDIO_ONLY_REQ = 0b0010
MSG_FULL_SERVER_RESP = 0b1001
MSG_ERROR_RESP = 0b1111
FLAG_NONE = 0b0000
FLAG_LAST = 0b0010

TTS_SUBMIT_URL = "https://openspeech.bytedance.com/api/v1/tts_async/submit"
TTS_QUERY_URL = "https://openspeech.bytedance.com/api/v1/tts_async/query"


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _convert_to_wav16k_mono(src: Path) -> Path:
    fd, tmp = tempfile.mkstemp(prefix="volc_asr_", suffix=".wav")
    Path(tmp).unlink(missing_ok=True)
    out = Path(tmp)
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-ac", "1", "-ar", "16000", "-f", "wav", str(out),
    ])
    return out


def _build_header(msg_type: int, flags: int, serialization: int, compression: int) -> bytes:
    b0 = ((PROTOCOL_VERSION & 0x0F) << 4) | (HEADER_SIZE_UNITS & 0x0F)
    b1 = ((msg_type & 0x0F) << 4) | (flags & 0x0F)
    b2 = ((serialization & 0x0F) << 4) | (compression & 0x0F)
    return bytes([b0, b1, b2, 0])


def _build_frame(msg_type: int, flags: int, serialization: int, compression: int, payload: bytes) -> bytes:
    header = _build_header(msg_type, flags, serialization, compression)
    data = gzip.compress(payload) if compression == COMP_GZIP and payload else payload
    return header + struct.pack(">I", len(data)) + data


def _read_wav_chunks(wav_path: Path, chunk_ms: int):
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        if sr != 16000 or nch != 1 or sw != 2:
            raise RuntimeError(f"expect 16k mono s16 wav, got rate={sr} ch={nch} sw={sw}")
        frames_per_chunk = max(1, int(sr * chunk_ms / 1000.0))
        while True:
            data = wf.readframes(frames_per_chunk)
            if not data:
                break
            yield data


def _parse_server_frame(raw: bytes) -> dict:
    if len(raw) < 8:
        return {}
    b0, b1, b2, _ = raw[:4]
    header_len = (b0 & 0x0F) * 4
    msg_type = (b1 >> 4) & 0x0F
    flags = b1 & 0x0F
    serialization = (b2 >> 4) & 0x0F
    compression = b2 & 0x0F
    offset = header_len

    if msg_type == MSG_ERROR_RESP:
        if len(raw) < offset + 8:
            return {"error": "malformed_error_frame"}
        code = struct.unpack(">I", raw[offset : offset + 4])[0]
        size = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
        msg = raw[offset + 8 : offset + 8 + size].decode("utf-8", errors="ignore")
        return {"error": msg, "code": code}

    if flags in (0b0001, 0b0011):
        offset += 4
    size = struct.unpack(">I", raw[offset : offset + 4])[0]
    payload = raw[offset + 4 : offset + 4 + size]
    if compression == COMP_GZIP and payload:
        payload = gzip.decompress(payload)
    if serialization == SER_JSON and payload:
        return json.loads(payload.decode("utf-8", errors="ignore"))
    return {}


async def _asr_ws_transcribe(wav_path: Path, language: str = "zh-CN", chunk_ms: int = 200) -> str:
    headers = {
        "X-Api-App-Key": VOLC_APP_KEY,
        "X-Api-Access-Key": VOLC_ACCESS_KEY,
        "X-Api-Resource-Id": VOLC_ASR_RESOURCE_ID,
        "X-Api-Connect-Id": str(uuid.uuid4()),
    }
    req_payload = {
        "user": {"uid": "prod-pipeline"},
        "audio": {
            "format": "wav",
            "codec": "raw",
            "rate": 16000,
            "bits": 16,
            "channel": 1,
            "language": language,
        },
        "request": {
            "model_name": "bigmodel",
            "show_utterances": True,
            "result_type": "single",
            "enable_itn": True,
            "enable_punc": True,
        },
    }

    best_text = ""
    async with websockets.connect(VOLC_ASR_WS_URL, extra_headers=headers, max_size=20 * 1024 * 1024) as ws:
        first = _build_frame(
            MSG_FULL_CLIENT_REQ,
            FLAG_NONE,
            SER_JSON,
            COMP_GZIP,
            json.dumps(req_payload, ensure_ascii=False).encode("utf-8"),
        )
        await ws.send(first)

        async def recv_until_timeout(timeout_s: float = 0.02):
            nonlocal best_text
            try:
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=timeout_s)
                    if not isinstance(raw, bytes):
                        continue
                    msg = _parse_server_frame(raw)
                    if not isinstance(msg, dict):
                        continue
                    result = msg.get("result") or {}
                    if isinstance(result, dict):
                        t = (result.get("text") or "").strip()
                        if t:
                            best_text = t
            except asyncio.TimeoutError:
                return

        for chunk in _read_wav_chunks(wav_path, chunk_ms):
            frame = _build_frame(MSG_AUDIO_ONLY_REQ, FLAG_NONE, SER_NONE, COMP_GZIP, chunk)
            await ws.send(frame)
            await recv_until_timeout()
            await asyncio.sleep(chunk_ms / 1000.0)

        await ws.send(_build_frame(MSG_AUDIO_ONLY_REQ, FLAG_LAST, SER_NONE, COMP_GZIP, b""))
        end_by = time.time() + 8
        while time.time() < end_by:
            await recv_until_timeout(timeout_s=0.2)

    return best_text


def _chat_completion(user_text: str, system_prompt: str) -> str:
    if not VOLC_LLM_BASE_URL or not VOLC_LLM_MODEL or not VOLC_LLM_API_KEY:
        raise RuntimeError("missing VOLC_LLM_BASE_URL / VOLC_LLM_MODEL / VOLC_LLM_API_KEY")

    body = {
        "model": VOLC_LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
    }
    req = urllib.request.Request(
        f"{VOLC_LLM_BASE_URL.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {VOLC_LLM_API_KEY}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        ret = json.loads(resp.read().decode("utf-8"))
    return (((ret.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()


def _tts_submit(text: str) -> str:
    if not VOLC_TTS_APPID or not VOLC_TTS_AUTHORIZATION or not VOLC_TTS_RESOURCE_ID or not VOLC_TTS_VOICE_TYPE:
        raise RuntimeError("missing VOLC_TTS_* env vars")

    headers = {
        "Content-Type": "application/json",
        "Resource-Id": VOLC_TTS_RESOURCE_ID,
        "Authorization": VOLC_TTS_AUTHORIZATION,
    }
    payload = {
        "appid": VOLC_TTS_APPID,
        "reqid": str(uuid.uuid4()),
        "text": text,
        "format": VOLC_TTS_FORMAT,
        "voice_type": VOLC_TTS_VOICE_TYPE,
    }
    req = urllib.request.Request(
        TTS_SUBMIT_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        ret = json.loads(resp.read().decode("utf-8"))
    task_id = ret.get("task_id")
    if not task_id:
        raise RuntimeError(f"tts submit failed: {ret}")
    return task_id


def _tts_query(task_id: str) -> dict:
    headers = {
        "Resource-Id": VOLC_TTS_RESOURCE_ID,
        "Authorization": VOLC_TTS_AUTHORIZATION,
    }
    qs = urllib.parse.urlencode({"appid": VOLC_TTS_APPID, "task_id": task_id})
    req = urllib.request.Request(f"{TTS_QUERY_URL}?{qs}", headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _tts_wait_download(task_id: str, timeout_s: int = 1800) -> tuple[bytes, str]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ret = _tts_query(task_id)
        status = int(ret.get("task_status", -1))
        if status == 1:
            url = ret.get("audio_url") or ""
            if not url:
                raise RuntimeError("tts success but missing audio_url")
            with urllib.request.urlopen(url, timeout=120) as resp:
                return resp.read(), url
        if status == 2:
            raise RuntimeError(f"tts failed: {ret}")
        time.sleep(3)
    raise RuntimeError("tts query timeout")


def run_production_pipeline(audio_path: str, user_prompt: str | None = None, output_path: str | None = None) -> dict:
    if not VOLC_APP_KEY or not VOLC_ACCESS_KEY:
        raise RuntimeError("missing VOLC_APP_KEY / VOLC_ACCESS_KEY")

    src = Path(audio_path).expanduser().resolve()
    if not src.exists():
        raise RuntimeError(f"audio file not found: {src}")

    wav = _convert_to_wav16k_mono(src)
    try:
        asr_text = asyncio.run(_asr_ws_transcribe(wav))
    finally:
        wav.unlink(missing_ok=True)

    if not asr_text:
        raise RuntimeError("asr empty result")

    prompt = user_prompt or "请基于用户语音转写内容，给出简洁自然的中文回复。"
    llm_text = _chat_completion(asr_text, prompt)
    if not llm_text:
        llm_text = "收到。"

    task_id = _tts_submit(llm_text)
    audio_bytes, audio_url = _tts_wait_download(task_id)

    out = Path(output_path).expanduser().resolve() if output_path else (OUTDIR / f"volc_prod_{task_id}.{VOLC_TTS_FORMAT}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(audio_bytes)

    return {
        "asr_text": asr_text,
        "llm_text": llm_text,
        "tts_task_id": task_id,
        "tts_audio_url": audio_url,
        "output_path": str(out),
    }
