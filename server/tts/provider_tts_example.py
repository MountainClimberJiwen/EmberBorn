#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clone_server.config import DEFAULT_REF, OUTDIR  # noqa: E402
from server.tts import create_tts_provider  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="TTS provider abstraction example")
    parser.add_argument("--method", default="openvoice_local", help="openvoice_local | gpt_sovits | doubao_tts")
    parser.add_argument("--reference", default=str(DEFAULT_REF))
    parser.add_argument("--text", required=True)
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--speed", type=float, default=0.96)
    parser.add_argument("--output", default=str(OUTDIR / "provider_tts_example.mp3"))
    args = parser.parse_args()

    provider = create_tts_provider(
        method=args.method,
        reference=args.reference,
        tau=args.tau,
        speed=args.speed,
    )
    ok, msg = provider.prewarm()
    if not ok:
        raise SystemExit(f"prewarm failed: {msg}")

    mp3 = provider.synthesize_sentence_mp3(args.text)
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(mp3)
    print(f"done: {out} bytes={len(mp3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
