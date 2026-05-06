#!/usr/bin/env python3
"""Fake UDP audio client for server/udp_server.py.

Send local audio file as 16k mono PCM frames over UDP.

Examples:
  python server/fake_udp_client.py \
    --audio samples/input.wav

  python server/fake_udp_client.py \
    --audio samples/input.wav --host 127.0.0.1 --port 10086 --frame-ms 30 --speed 1.0
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # bytes (pcm_s16le)


def decode_to_pcm16k_mono(audio_path: Path) -> bytes:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        str(CHANNELS),
        "-ar",
        str(SAMPLE_RATE),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    return proc.stdout


def iter_frames(pcm: bytes, frame_bytes: int):
    i = 0
    n = len(pcm)
    while i < n:
        chunk = pcm[i : i + frame_bytes]
        if not chunk:
            break
        if len(chunk) < frame_bytes:
            chunk = chunk + b"\x00" * (frame_bytes - len(chunk))
        yield chunk
        i += frame_bytes


def _pick_player() -> str | None:
    if shutil.which("ffplay"):
        return "ffplay"
    if shutil.which("afplay"):
        return "afplay"
    return None


def _playback_worker(play_q: "queue.Queue[bytes]", stop_evt: threading.Event) -> None:
    player = _pick_player()
    if not player:
        print("playback disabled: neither ffplay nor afplay found")
        return
    while not stop_evt.is_set():
        try:
            mp3 = play_q.get(timeout=0.2)
        except queue.Empty:
            continue
        if not mp3:
            continue
        try:
            if player == "ffplay":
                subprocess.run(
                    ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", "-i", "pipe:0"],
                    input=mp3,
                    check=False,
                )
            else:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                    f.write(mp3)
                    tmp = f.name
                subprocess.run(["afplay", tmp], check=False)
                Path(tmp).unlink(missing_ok=True)
        except Exception as e:
            print(f"playback error: {e}")


def _receiver_loop(
    sock: socket.socket,
    stop_evt: threading.Event,
    play_q: "queue.Queue[bytes]",
    play_audio: bool,
    max_wait_sec: float,
    idle_timeout_sec: float,
) -> None:
    chunks: dict[int, bytes] = {}
    total_chunks = 0
    got_tts_start = False
    recv_start = time.perf_counter()
    last_rx = recv_start

    while not stop_evt.is_set():
        now = time.perf_counter()
        if now - recv_start > max_wait_sec:
            print(f"receiver timeout: max_wait_sec={max_wait_sec}")
            break
        if now - last_rx > idle_timeout_sec and got_tts_start:
            print(f"receiver idle timeout: {idle_timeout_sec}s")
            break
        try:
            data, _addr = sock.recvfrom(65535)
        except socket.timeout:
            continue
        last_rx = time.perf_counter()

        if data.startswith(b"JSON:"):
            try:
                msg = json.loads(data[5:].decode("utf-8", errors="ignore"))
            except Exception:
                print("json decode error")
                continue
            mtype = msg.get("type")
            if mtype == "tts.start":
                got_tts_start = True
                chunks.clear()
                total_chunks = 0
                print(f"recv tts.start: {msg}")
            elif mtype == "tts.done":
                print(f"recv tts.done: {msg}")
                if total_chunks > 0 and len(chunks) == total_chunks:
                    mp3 = b"".join(chunks[i] for i in range(total_chunks))
                    print(f"assembled mp3 bytes={len(mp3)} chunks={total_chunks}")
                    if play_audio:
                        play_q.put(mp3)
                else:
                    print(f"incomplete audio: got={len(chunks)} total={total_chunks}")
                chunks.clear()
                total_chunks = 0
            elif mtype in {"llm.delta", "llm.stream.done"}:
                text = msg.get("text", "")
                if text:
                    print(f"{mtype}: {text}")
            else:
                print(f"recv {msg}")
            continue

        if data.startswith(b"AUD0") and len(data) >= 12:
            seq = int.from_bytes(data[4:8], "big")
            total = int.from_bytes(data[8:12], "big")
            payload = data[12:]
            total_chunks = total
            chunks[seq] = payload
            continue


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, help="local audio file path (wav/mp3/m4a/...)" )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10086)
    parser.add_argument("--frame-ms", type=int, default=30, choices=[10, 20, 30])
    parser.add_argument("--speed", type=float, default=1.0, help="1.0=real-time, 2.0=faster, 0.5=slower")
    parser.add_argument("--tail-silence-ms", type=int, default=1200, help="extra silence to trigger VAD end")
    parser.add_argument("--listen-seconds", type=float, default=120.0, help="max seconds to wait for server reply")
    parser.add_argument("--idle-timeout", type=float, default=12.0, help="stop receiver after idle seconds")
    parser.add_argument("--no-play", action="store_true", help="do not play received audio")
    args = parser.parse_args()

    audio = Path(args.audio).expanduser().resolve()
    if not audio.exists():
        raise SystemExit(f"audio not found: {audio}")

    pcm = decode_to_pcm16k_mono(audio)
    frame_bytes = SAMPLE_RATE * SAMPLE_WIDTH * CHANNELS * args.frame_ms // 1000
    frame_interval = (args.frame_ms / 1000.0) / max(args.speed, 0.01)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.2)
    addr = (args.host, args.port)

    stop_evt = threading.Event()
    play_q: "queue.Queue[bytes]" = queue.Queue()
    if not args.no_play:
        threading.Thread(target=_playback_worker, args=(play_q, stop_evt), daemon=True).start()
    recv_thread = threading.Thread(
        target=_receiver_loop,
        args=(sock, stop_evt, play_q, not args.no_play, float(args.listen_seconds), float(args.idle_timeout)),
        daemon=True,
    )
    recv_thread.start()

    sent = 0
    t0 = time.perf_counter()
    for frame in iter_frames(pcm, frame_bytes):
        sock.sendto(frame, addr)
        sent += 1
        time.sleep(frame_interval)

    # Send tail silence so UDP server VAD can close utterance and run STT.
    silence_frames = max(1, args.tail_silence_ms // args.frame_ms)
    silence = b"\x00" * frame_bytes
    for _ in range(silence_frames):
        sock.sendto(silence, addr)
        sent += 1
        time.sleep(frame_interval)

    dt = time.perf_counter() - t0
    dur_sec = len(pcm) / (SAMPLE_RATE * SAMPLE_WIDTH * CHANNELS)
    print(
        f"done: host={args.host}:{args.port}, audio={audio}, frames={sent}, "
        f"audio_sec={dur_sec:.2f}, send_sec={dt:.2f}, speed={args.speed}"
    )
    recv_thread.join(timeout=max(0.1, args.listen_seconds + 1))
    stop_evt.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
