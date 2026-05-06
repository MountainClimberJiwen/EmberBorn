#!/usr/bin/env python3
"""Local STT example based on clone_server/providers/stt.py.

Usage:
  python server/stt/local_stt_example.py \
    --audio samples/input.wav \
    --language zh

Fast mode (tiny):
  WHISPER_MODEL_FAST=tiny python server/stt/local_stt_example.py \
    --audio samples/input.wav --language zh --fast
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Ensure project root is importable when running as a standalone script.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clone_server.providers.stt import transcribe_audio_to_text  # noqa: E402


def get_audio_duration_sec(audio: Path) -> float | None:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio),
            ],
            text=True,
        ).strip()
        return float(out)
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, help="audio path, e.g. wav/mp3/m4a")
    parser.add_argument("--language", default="zh", help="whisper language code, e.g. zh/en")
    parser.add_argument("--fast", action="store_true", help="use WHISPER_MODEL_FAST (default tiny)")
    parser.add_argument("--repeat", type=int, default=1, help="number of runs for latency metrics")
    args = parser.parse_args()

    audio = Path(args.audio).expanduser().resolve()
    if not audio.exists():
        raise SystemExit(f"audio not found: {audio}")

    repeat = max(1, args.repeat)
    audio_duration_sec = get_audio_duration_sec(audio)

    latencies_ms: list[float] = []
    text = ""
    for _ in range(repeat):
        t0 = time.perf_counter()
        text = transcribe_audio_to_text(audio_path=audio, language=args.language, fast=args.fast)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    first_ms = latencies_ms[0]
    steady_ms = latencies_ms[-1]
    avg_ms = statistics.mean(latencies_ms)
    p50_ms = statistics.median(latencies_ms)
    p95_ms = max(latencies_ms) if repeat < 20 else statistics.quantiles(latencies_ms, n=100)[94]
    model_load_estimate_ms = max(0.0, first_ms - steady_ms) if repeat >= 2 else None

    rtf = None
    if audio_duration_sec and audio_duration_sec > 0:
        rtf = (avg_ms / 1000.0) / audio_duration_sec

    out = {
        "audio": str(audio),
        "language": args.language,
        "fast": args.fast,
        "text": text,
        "metrics": {
            "repeat": repeat,
            "audio_duration_sec": audio_duration_sec,
            "latency_ms_first": round(first_ms, 2),
            "latency_ms_steady": round(steady_ms, 2),
            "latency_ms_avg": round(avg_ms, 2),
            "latency_ms_p50": round(p50_ms, 2),
            "latency_ms_p95": round(p95_ms, 2),
            "model_load_estimate_ms": round(model_load_estimate_ms, 2) if model_load_estimate_ms is not None else None,
            "rtf_avg": round(rtf, 4) if rtf is not None else None,
            "text_chars": len(text),
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
