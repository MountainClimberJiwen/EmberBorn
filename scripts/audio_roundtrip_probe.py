#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import ssl
import time
from pathlib import Path

import websockets


def _format_from_path(path: Path) -> str:
    ext = path.suffix.lower().strip(".")
    return ext or "wav"


def _ssl_context(insecure: bool) -> ssl.SSLContext | None:
    if not insecure:
        return None
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _auth_headers(user: str | None) -> dict[str, str] | None:
    if not user:
        return None
    token = base64.b64encode(user.encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


async def run(args: argparse.Namespace) -> int:
    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.exists():
        raise SystemExit(f"audio not found: {audio_path}")

    raw = audio_path.read_bytes()
    payload = {
        "input_audio_b64": base64.b64encode(raw).decode("ascii"),
        "input_audio_format": args.input_format or _format_from_path(audio_path),
        "frame_ms": args.frame_ms,
        "speed": args.speed,
        "tail_silence_ms": args.tail_silence_ms,
        "listen_seconds": args.listen_seconds,
        "idle_timeout": args.idle_timeout,
        "merge_segments": args.merge_segments,
    }
    if args.udp_host:
        payload["udp_host"] = args.udp_host
    if args.udp_port:
        payload["udp_port"] = args.udp_port

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    audio_out = bytearray()
    t0 = time.perf_counter()

    print(f"url: {args.url}")
    print(f"send_audio: {audio_path} ({len(raw)} bytes, format={payload['input_audio_format']})")
    udp_host = payload.get("udp_host", "server-default")
    udp_port = payload.get("udp_port", "server-default")
    print(f"udp_target_from_bridge: {udp_host}:{udp_port}")

    async with websockets.connect(
        args.url,
        additional_headers=_auth_headers(args.user),
        ssl=_ssl_context(args.insecure),
        open_timeout=args.timeout,
        ping_interval=None,
        max_size=50 * 1024 * 1024,
    ) as ws:
        await ws.send(json.dumps(payload, ensure_ascii=False))
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=args.timeout))
            typ = msg.get("type")
            if typ in {"bridge.start", "bridge.received", "bridge.decoded", "bridge.done", "tts.start", "tts.done", "audio.done", "bridge.recv_timeout"}:
                print(f"recv: {json.dumps(msg, ensure_ascii=False)[:1000]}")
            elif typ == "text.delta":
                print(msg.get("text", ""), end="", flush=True)
            elif typ in {"text.done", "tts.segment_done"}:
                print(f"\nrecv: {json.dumps(msg, ensure_ascii=False)[:1000]}")
            elif typ in {"audio.segment", "audio.chunk"}:
                chunk = base64.b64decode(msg.get("data") or "")
                audio_out.extend(chunk)
                print(f"\nrecv: {typ} bytes={len(chunk)} total_audio={len(audio_out)}")
            elif typ == "error":
                print(f"\nerror: {msg.get('message')}")
                return 1
            elif typ == "done":
                print("\nrecv: done")
                break
            else:
                print(f"recv: {json.dumps(msg, ensure_ascii=False)[:1000]}")

    output.write_bytes(audio_out)
    dt = time.perf_counter() - t0
    print(f"wrote_return_audio: {output} ({len(audio_out)} bytes)")
    print(f"elapsed_sec: {dt:.2f}")
    return 0 if audio_out else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Send one audio file to UDP bridge over WebSocket and save returned audio.")
    parser.add_argument("--url", default="ws://127.0.0.1:8011/ws/udp-mic")
    parser.add_argument("--audio", default="output/input.wav")
    parser.add_argument("--output", default="output/public_roundtrip_return.mp3")
    parser.add_argument("--input-format")
    parser.add_argument("--udp-host", help="optional override; bridge defaults to 127.0.0.1")
    parser.add_argument("--udp-port", type=int, help="optional override; bridge defaults to 10086")
    parser.add_argument("--frame-ms", type=int, default=30)
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--tail-silence-ms", type=int, default=900)
    parser.add_argument("--listen-seconds", type=float, default=180)
    parser.add_argument("--idle-timeout", type=float, default=20)
    parser.add_argument("--merge-segments", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--user", help="basic auth as username:password for wss nginx URL")
    parser.add_argument("--insecure", action="store_true", help="skip TLS verification for wss")
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
