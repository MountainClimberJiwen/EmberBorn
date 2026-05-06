#!/usr/bin/env python3
"""Local TTS example using clone_server/providers/tts.py.

Usage:
  python server/tts/local_tts_example.py \
    --text '你好，欢迎使用语音服务。' \
    --reference assets/reference.wav \
    --output output/local_tts_example.mp3
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clone_server.config import DEFAULT_REF, OUTDIR  # noqa: E402
from clone_server.providers.tts import (  # noqa: E402
    ensure_local_tts_models,
    local_sentence_mp3_bytes,
    model_lock,
    normalize_for_zh_tts,
)

SENT_END = re.compile(r"(?<=[。！？!?])")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in SENT_END.split(text) if p.strip()]
    if not parts:
        return [text]
    return parts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--reference", default=str(DEFAULT_REF))
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--speed", type=float, default=0.9)
    parser.add_argument("--output", default=str(OUTDIR / "local_tts_example.mp3"))
    args = parser.parse_args()

    ref = Path(args.reference).expanduser().resolve()
    if not ref.exists():
        raise SystemExit(f"reference not found: {ref}")

    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    segments = split_sentences(args.text)
    if not segments:
        raise SystemExit("empty text")

    t0 = time.perf_counter()
    with model_lock:
        ensure_local_tts_models(ref)
    load_ms = (time.perf_counter() - t0) * 1000.0

    total_bytes = 0
    synth_ms = 0.0
    with out.open("wb") as f:
        for i, seg in enumerate(segments, 1):
            norm = normalize_for_zh_tts(seg)
            s0 = time.perf_counter()
            with model_lock:
                chunk = local_sentence_mp3_bytes(norm, tau=args.tau, speed=args.speed)
            synth_ms += (time.perf_counter() - s0) * 1000.0
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)
            print(f"[{i}/{len(segments)}] {norm}")

    print(
        f"done: output={out} bytes={total_bytes} segments={len(segments)} "
        f"model_load_ms={load_ms:.2f} synth_ms={synth_ms:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
