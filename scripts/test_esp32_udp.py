#!/usr/bin/env python3
"""模拟 ESP32 的 UDP 客户端发送方式，验证 UDP server 能否正确返回。"""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

UDP_PORT = 10086
PCM_CHUNK_SIZE = 960  # 30ms @ 16kHz/16bit/mono
FRAME_MS = 30
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2


def generate_sine_pcm(duration_sec: float = 3.0, freq: float = 440.0) -> bytes:
    """生成正弦波 PCM 16kHz mono s16le。"""
    import math
    import struct
    total_samples = int(SAMPLE_RATE * duration_sec)
    pcm = bytearray()
    amplitude = 32767 * 0.3
    for i in range(total_samples):
        sample = int(amplitude * math.sin(2 * math.pi * freq * i / SAMPLE_RATE))
        pcm.extend(struct.pack("<h", sample))
    return bytes(pcm)


def decode_mp3_to_pcm(mp3_path: Path) -> bytes:
    """用 ffmpeg 将 mp3 转为 16kHz mono s16le PCM。"""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(mp3_path),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode()}")
    return proc.stdout


def send_pcm_udp(pcm: bytes, host: str, port: int) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(2.0)

    server_addr = (host, port)
    n = len(pcm)
    offset = 0
    sent_frames = 0

    print(f"[发送] {n} bytes PCM -> {host}:{port}")
    t0 = time.perf_counter()
    while offset < n:
        chunk = pcm[offset:offset + PCM_CHUNK_SIZE]
        if len(chunk) < PCM_CHUNK_SIZE:
            chunk += b"\x00" * (PCM_CHUNK_SIZE - len(chunk))
        sock.sendto(chunk, server_addr)
        sent_frames += 1
        offset += PCM_CHUNK_SIZE
        time.sleep(FRAME_MS / 1000.0)

        # 模拟 ESP32 的发送间隙检查回复（非阻塞）
        import select
        ready, _, _ = select.select([sock], [], [], 0.001)
        if ready:
            try:
                data, _ = sock.recvfrom(1500)
                if data.startswith(b"JSON:"):
                    msg = data[5:].decode("utf-8", errors="ignore")
                    print(f"[早期回复] {msg[:200]}")
                elif data.startswith(b"AUD0"):
                    print(f"[早期音频] {len(data)} bytes")
            except BlockingIOError:
                pass

    dt = time.perf_counter() - t0
    print(f"[发送完成] {sent_frames} frames in {dt:.2f}s")

    # 发送尾音静音（模拟 ESP32 的结束）
    silence = b"\x00" * PCM_CHUNK_SIZE
    for _ in range(30):  # 约 900ms 静音
        sock.sendto(silence, server_addr)
        time.sleep(FRAME_MS / 1000.0)

    print("[接收] 等待服务器回复...")
    mp3_data = bytearray()
    json_count = 0
    audio_count = 0
    last_rx = time.perf_counter()
    no_data_sec = 0.0
    got_first_audio = False

    while True:
        try:
            data, _ = sock.recvfrom(1500)
        except socket.timeout:
            no_data_sec += 2.0
            if got_first_audio and no_data_sec > 5.0:
                print("[超时] 5秒无数据，结束")
                break
            if not got_first_audio and no_data_sec > 30.0:
                print("[超时] 30秒未收到首帧音频，结束")
                break
            continue

        no_data_sec = 0.0
        last_rx = time.perf_counter()

        if data.startswith(b"JSON:"):
            msg = data[5:].decode("utf-8", errors="ignore")
            json_count += 1
            print(f"[JSON] {msg[:300]}")
            if '"type":"done"' in msg or '"type":"error"' in msg:
                print("[结束] 收到 done/error")
                break
        elif data.startswith(b"AUD0") and len(data) >= 12:
            payload = data[12:]
            audio_count += 1
            mp3_data.extend(payload)
            if not got_first_audio:
                got_first_audio = True
                print(f"[首帧音频] {len(payload)} bytes")
            elif audio_count % 10 == 0:
                print(f"[音频] 累计 {len(mp3_data)} bytes ({audio_count} chunks)")
        else:
            print(f"[未知] {len(data)} bytes: {data[:20]}")

    print(f"\n[统计] JSON={json_count}  AudioChunks={audio_count}  MP3={len(mp3_data)} bytes")
    if mp3_data:
        out = Path("output/esp32_udp_test_return.mp3")
        out.write_bytes(mp3_data)
        print(f"[保存] {out}")
    sock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Test UDP server with ESP32-like client")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=UDP_PORT)
    parser.add_argument("--audio", help="mp3/wav file to send (or auto-generate sine wave)")
    parser.add_argument("--duration", type=float, default=3.0, help="sine wave duration in seconds")
    args = parser.parse_args()

    if args.audio:
        pcm = decode_mp3_to_pcm(Path(args.audio))
    else:
        pcm = generate_sine_pcm(args.duration)
        print(f"[生成] {len(pcm)} bytes sine PCM ({args.duration}s)")

    send_pcm_udp(pcm, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
