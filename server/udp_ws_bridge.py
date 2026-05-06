#!/usr/bin/env python3
from __future__ import annotations

import base64
import json
import socket
import subprocess
import tempfile
import time
import asyncio
import binascii
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

app = FastAPI(title="UDP WS Bridge")
ROOT = Path(__file__).resolve().parents[1]
CLIENT_HTML = ROOT / "public" / "ws_test_client.html"


class AudioDecodeError(RuntimeError):
    pass


@app.get("/health")
def health():
    return JSONResponse({"ok": True})


@app.get("/client/test")
def client_test():
    if not CLIENT_HTML.exists():
        return JSONResponse({"ok": False, "error": f"not found: {CLIENT_HTML}"}, status_code=404)
    return FileResponse(str(CLIENT_HTML), media_type="text/html")


def _clean_input_format(input_format: str) -> str:
    fmt = (input_format or "webm").strip().lower()
    fmt = fmt.split(";", 1)[0].strip()
    fmt = fmt.rsplit("/", 1)[-1].strip(".")
    if fmt in {"x-m4a", "m4a"}:
        return "m4a"
    if fmt in {"mpeg", "mp3"}:
        return "mp3"
    if fmt in {"wave", "wav"}:
        return "wav"
    if fmt in {"ogg", "oga"}:
        return "ogg"
    if fmt in {"mp4", "aac", "webm"}:
        return fmt
    return "webm"


def _run_media_probe(src: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=format_name,duration:stream=codec_name,codec_type,sample_rate,channels",
        "-of", "json",
        str(src),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip()}
    try:
        parsed = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        parsed = {"raw": proc.stdout}
    parsed["ok"] = True
    return parsed


def decode_audio_to_pcm16k_mono(raw_bytes: bytes, input_format: str) -> tuple[bytes, dict]:
    if not raw_bytes:
        raise AudioDecodeError("empty audio payload")

    with tempfile.TemporaryDirectory(prefix="udp_bridge_") as td:
        tdp = Path(td)
        src = tdp / f"in.{_clean_input_format(input_format)}"
        src.write_bytes(raw_bytes)
        probe = _run_media_probe(src)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src),
            "-f", "s16le", "-acodec", "pcm_s16le",
            "-ac", "1", "-ar", "16000", "pipe:1",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            probe_summary = json.dumps(probe, ensure_ascii=False)[:800]
            raise AudioDecodeError(f"ffmpeg decode failed: {stderr}; probe={probe_summary}")
        if not proc.stdout:
            probe_summary = json.dumps(probe, ensure_ascii=False)[:800]
            raise AudioDecodeError(f"ffmpeg decoded empty PCM; probe={probe_summary}")
        return proc.stdout, probe


def send_pcm_udp(
    pcm: bytes, sock: socket.socket, host: str, port: int, frame_ms: int, speed: float, tail_silence_ms: int
) -> dict:
    sample_rate = 16000
    channels = 1
    sample_width = 2
    frame_bytes = sample_rate * channels * sample_width * frame_ms // 1000
    interval = (frame_ms / 1000.0) / max(speed, 0.01)

    sent = 0
    t0 = time.perf_counter()

    i = 0
    n = len(pcm)
    while i < n:
        chunk = pcm[i:i + frame_bytes]
        if len(chunk) < frame_bytes:
            chunk += b"\x00" * (frame_bytes - len(chunk))
        sock.sendto(chunk, (host, port))
        sent += 1
        i += frame_bytes
        time.sleep(interval)

    silence_frames = max(1, tail_silence_ms // frame_ms)
    silence = b"\x00" * frame_bytes
    for _ in range(silence_frames):
        sock.sendto(silence, (host, port))
        sent += 1
        time.sleep(interval)

    dt = time.perf_counter() - t0
    dur_sec = len(pcm) / (sample_rate * channels * sample_width)
    return {
        "frames": sent,
        "audio_sec": round(dur_sec, 2),
        "send_sec": round(dt, 2),
    }


def recv_udp_events(
    sock: socket.socket, listen_seconds: float, idle_timeout: float, merge_segments: int = 2
) -> list[dict]:
    t0 = time.perf_counter()
    last_rx = t0
    events: list[dict] = []
    chunks: dict[int, bytes] = {}
    total_chunks = 0
    got_tts_start = False
    merged_audio = bytearray()
    merged_count = 0

    def flush_merged():
        nonlocal merged_audio, merged_count
        if merged_audio:
            events.append({"type": "audio.segment", "data": base64.b64encode(bytes(merged_audio)).decode("ascii")})
            events.append({"type": "audio.done", "segments": merged_count, "bytes": len(merged_audio)})
            merged_audio = bytearray()
            merged_count = 0

    while True:
        now = time.perf_counter()
        if now - t0 > listen_seconds:
            flush_merged()
            events.append({"type": "bridge.recv_timeout", "reason": "max_wait"})
            break
        if got_tts_start and (now - last_rx) > idle_timeout:
            flush_merged()
            events.append({"type": "bridge.recv_timeout", "reason": "idle"})
            break
        try:
            data, _ = sock.recvfrom(65535)
        except socket.timeout:
            continue
        last_rx = time.perf_counter()

        if data.startswith(b"JSON:"):
            try:
                msg = json.loads(data[5:].decode("utf-8", errors="ignore"))
            except Exception:
                events.append({"type": "bridge.warn", "message": "json_decode_error"})
                continue
            mtype = msg.get("type")
            if mtype == "llm.delta":
                events.append({"type": "text.delta", "text": msg.get("text", "")})
            elif mtype == "llm.stream.done":
                events.append({"type": "text.done", "text": msg.get("text", "")})
                if not got_tts_start:
                    break
            elif mtype == "tts.stream.done":
                flush_merged()
                events.append({"type": "tts.stream.done", "meta": msg})
                break
            elif mtype == "tts.start":
                got_tts_start = True
                chunks.clear()
                total_chunks = 0
                events.append({"type": "tts.start", "meta": msg})
            elif mtype == "tts.done":
                events.append({"type": "tts.done", "meta": msg})
                if total_chunks > 0 and len(chunks) == total_chunks:
                    mp3 = b"".join(chunks.get(i, b"") for i in range(total_chunks))
                    if mp3:
                        merged_audio.extend(mp3)
                        merged_count += 1
                        # Balance latency and smoothness: merge a few sentence-segments before playback.
                        if merged_count >= max(1, int(merge_segments)):
                            flush_merged()
                    events.append({"type": "tts.segment_done", "chunks": total_chunks, "bytes": len(mp3)})
                else:
                    events.append(
                        {"type": "bridge.warn", "message": f"incomplete_audio got={len(chunks)} total={total_chunks}"}
                    )
                chunks.clear()
                total_chunks = 0
                continue
            else:
                events.append({"type": "bridge.json", "payload": msg})
            continue

        if data.startswith(b"AUD0") and len(data) >= 12:
            seq = int.from_bytes(data[4:8], "big")
            total = int.from_bytes(data[8:12], "big")
            payload = data[12:]
            total_chunks = total
            chunks[seq] = payload
            continue

    return events


@app.websocket("/ws/udp-mic")
async def ws_udp_mic(ws: WebSocket):
    await ws.accept()
    try:
        req = await ws.receive_json()
        b64 = (req.get("input_audio_b64") or "").strip()
        if not b64:
            await ws.send_json({"type": "error", "message": "input_audio_b64 is required"})
            return
        input_format = (req.get("input_audio_format") or "webm").strip().lower()
        host = (req.get("udp_host") or "127.0.0.1").strip()
        port = int(req.get("udp_port", 10086))
        frame_ms = int(req.get("frame_ms", 30))
        speed = float(req.get("speed", 1.0))
        tail_silence_ms = int(req.get("tail_silence_ms", 1200))
        listen_seconds = float(req.get("listen_seconds", 120))
        idle_timeout = float(req.get("idle_timeout", 12))
        merge_segments = int(req.get("merge_segments", 2))

        await ws.send_json({"type": "bridge.start", "udp": f"{host}:{port}", "format": input_format})
        if "," in b64:
            b64 = b64.rsplit(",", 1)[-1]
        raw = base64.b64decode(b64, validate=True)
        await ws.send_json({"type": "bridge.received", "bytes": len(raw)})
        pcm, probe = await asyncio.to_thread(decode_audio_to_pcm16k_mono, raw, input_format)
        await ws.send_json({"type": "bridge.decoded", "pcm_bytes": len(pcm), "probe": probe})
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.2)
        stat = await asyncio.to_thread(send_pcm_udp, pcm, sock, host, port, frame_ms, speed, tail_silence_ms)
        await ws.send_json({"type": "bridge.done", **stat})
        events = await asyncio.to_thread(recv_udp_events, sock, listen_seconds, idle_timeout, merge_segments)
        for ev in events:
            await ws.send_json(ev)
        await ws.send_json({"type": "done"})
        sock.close()
    except WebSocketDisconnect:
        return
    except (AudioDecodeError, binascii.Error) as e:
        await ws.send_json({"type": "error", "message": f"audio_decode_failed: {e}"})
    except Exception as e:
        await ws.send_json({"type": "error", "message": str(e) or type(e).__name__})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8011, reload=False)
