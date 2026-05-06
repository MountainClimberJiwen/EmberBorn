from __future__ import annotations

import argparse
import base64
import json
import os
import uuid
from pathlib import Path
from typing import Any

import requests

from server.tts.base import TTSProvider


DEFAULT_TEXT = "你好，这是一个火山云 TTS Python 演示。"
DEFAULT_OUTPUT = "output.mp3"
DEFAULT_SPEAKER = "zh_female_wenroushunv_mars_bigtts"
DEFAULT_RESOURCE_ID = "seed-tts-1.0"
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_FORMAT = "mp3"
DEFAULT_UID = "hermes-demo"
DEFAULT_NAMESPACE = "BidirectionalTTS"
DEFAULT_TIMEOUT = 60
API_URL = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"


def env_first(*keys: str, default: str = "") -> str:
    for key in keys:
        value = os.environ.get(key, "").strip()
        if value and not value.lower().startswith("your-"):
            return value
    return default


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def build_payload(
    text: str,
    speaker: str,
    audio_format: str = DEFAULT_FORMAT,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    uid: str = DEFAULT_UID,
    namespace: str = DEFAULT_NAMESPACE,
    model: str | None = None,
) -> dict[str, Any]:
    req_params: dict[str, Any] = {
        "text": text,
        "speaker": speaker,
        "audio_params": {
            "format": audio_format,
            "sample_rate": sample_rate,
        },
    }
    if model:
        req_params["model"] = model

    return {
        "user": {"uid": uid},
        "namespace": namespace,
        "req_params": req_params,
    }


def parse_response_lines(response_body: bytes | str) -> dict[str, Any]:
    audio_chunks: list[bytes] = []
    usage: dict[str, Any] = {}
    sentences: list[str] = []
    if isinstance(response_body, bytes):
        response_text = response_body.decode("utf-8", errors="replace")
    else:
        response_text = response_body

    for line in response_text.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        data = obj.get("data")
        if isinstance(data, str) and data:
            audio_chunks.append(base64.b64decode(data))
        sentence = obj.get("sentence")
        if isinstance(sentence, dict) and sentence.get("text"):
            sentences.append(sentence["text"])
        usage_obj = obj.get("usage")
        if isinstance(usage_obj, dict):
            usage = usage_obj

    return {
        "audio_bytes": b"".join(audio_chunks),
        "usage": usage,
        "sentences": sentences,
    }


def synthesize_bytes(
    text: str,
    api_key: str,
    resource_id: str = DEFAULT_RESOURCE_ID,
    speaker: str = DEFAULT_SPEAKER,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    audio_format: str = DEFAULT_FORMAT,
    uid: str = DEFAULT_UID,
    model: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    headers = {
        "X-Api-Key": api_key,
        "X-Api-Resource-Id": resource_id,
        "X-Api-Request-Id": str(uuid.uuid4()),
        "X-Control-Require-Usage-Tokens-Return": "*",
        "Content-Type": "application/json; charset=utf-8",
    }
    payload = build_payload(
        text=text,
        speaker=speaker,
        audio_format=audio_format,
        sample_rate=sample_rate,
        uid=uid,
        model=model,
    )

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    response = requests.post(API_URL, headers=headers, data=body, timeout=timeout)
    response.raise_for_status()
    parsed = parse_response_lines(response.content)

    if not parsed["audio_bytes"]:
        body_text = response.content.decode("utf-8", errors="replace")
        raise RuntimeError(f"No audio data returned: {body_text[:500]}")

    return parsed


def synthesize(
    text: str,
    output_path: Path,
    api_key: str,
    resource_id: str = DEFAULT_RESOURCE_ID,
    speaker: str = DEFAULT_SPEAKER,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    audio_format: str = DEFAULT_FORMAT,
    uid: str = DEFAULT_UID,
    model: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    parsed = synthesize_bytes(
        text=text,
        api_key=api_key,
        resource_id=resource_id,
        speaker=speaker,
        sample_rate=sample_rate,
        audio_format=audio_format,
        uid=uid,
        model=model,
        timeout=timeout,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(parsed["audio_bytes"])

    return {
        "output_path": str(output_path.resolve()),
        "bytes_written": len(parsed["audio_bytes"]),
        "usage": parsed["usage"],
        "sentences": parsed["sentences"],
    }


class DoubaoTTSProvider(TTSProvider):
    def __init__(
        self,
        api_key: str,
        resource_id: str = DEFAULT_RESOURCE_ID,
        speaker: str = DEFAULT_SPEAKER,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        audio_format: str = DEFAULT_FORMAT,
        uid: str = DEFAULT_UID,
        model: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.api_key = api_key.strip()
        self.resource_id = resource_id
        self.speaker = speaker
        self.sample_rate = int(sample_rate)
        self.audio_format = audio_format
        self.uid = uid
        self.model = model
        self.timeout = int(timeout)

    @classmethod
    def from_env(cls) -> "DoubaoTTSProvider":
        return cls(
            api_key=env_first("DOUBAO_TTS_API_KEY", "VOLC_TTS_API_KEY"),
            resource_id=env_first("DOUBAO_TTS_RESOURCE_ID", "VOLC_TTS_RESOURCE_ID", default=DEFAULT_RESOURCE_ID),
            speaker=env_first("DOUBAO_TTS_SPEAKER", "VOLC_TTS_SPEAKER", default=DEFAULT_SPEAKER),
            sample_rate=int(env_first("DOUBAO_TTS_SAMPLE_RATE", "VOLC_TTS_SAMPLE_RATE", default=str(DEFAULT_SAMPLE_RATE))),
            audio_format=env_first("DOUBAO_TTS_AUDIO_FORMAT", "VOLC_TTS_AUDIO_FORMAT", default=DEFAULT_FORMAT),
            uid=env_first("DOUBAO_TTS_UID", "VOLC_TTS_UID", default=DEFAULT_UID),
            model=env_first("DOUBAO_TTS_MODEL", "VOLC_TTS_MODEL", default="") or None,
            timeout=int(env_first("DOUBAO_TTS_TIMEOUT", "VOLC_TTS_TIMEOUT", default=str(DEFAULT_TIMEOUT))),
        )

    def prewarm(self) -> tuple[bool, str | None]:
        if not self.api_key:
            return False, "DOUBAO_TTS_API_KEY or VOLC_TTS_API_KEY is required"
        if (self.audio_format or "").lower() != "mp3":
            return False, "doubao_tts provider must use mp3 output for the UDP audio pipeline"
        if not self.resource_id.strip():
            return False, "resource_id_empty"
        if not self.speaker.strip():
            return False, "speaker_empty"
        return True, "ok"

    def synthesize_sentence_mp3(self, sentence: str) -> bytes:
        sentence = (sentence or "").strip()
        if not sentence:
            return b""
        parsed = synthesize_bytes(
            text=sentence,
            api_key=self.api_key,
            resource_id=self.resource_id,
            speaker=self.speaker,
            sample_rate=self.sample_rate,
            audio_format=self.audio_format,
            uid=self.uid,
            model=self.model,
            timeout=self.timeout,
        )
        return parsed["audio_bytes"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Volcengine TTS Python demo")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Text to synthesize")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output audio path")
    parser.add_argument(
        "--speaker",
        default=os.environ.get("VOLC_TTS_SPEAKER", DEFAULT_SPEAKER),
        help="Speaker ID",
    )
    parser.add_argument(
        "--resource-id",
        default=os.environ.get("VOLC_TTS_RESOURCE_ID", DEFAULT_RESOURCE_ID),
        help="TTS resource ID",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=int(os.environ.get("VOLC_TTS_SAMPLE_RATE", str(DEFAULT_SAMPLE_RATE))),
        help="Audio sample rate",
    )
    parser.add_argument(
        "--audio-format",
        default=os.environ.get("VOLC_TTS_AUDIO_FORMAT", DEFAULT_FORMAT),
        help="Audio format, e.g. mp3/pcm/ogg_opus",
    )
    parser.add_argument(
        "--uid",
        default=os.environ.get("VOLC_TTS_UID", DEFAULT_UID),
        help="User UID sent to the API",
    )
    parser.add_argument("--model", default=None, help="Optional TTS model override")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="HTTP timeout in seconds")
    return parser.parse_args()


def main() -> None:
    env_path = Path(__file__).resolve().parents[2] / ".env"
    load_env_file(env_path)
    api_key = os.environ.get("VOLC_TTS_API_KEY")
    if not api_key:
        raise SystemExit("VOLC_TTS_API_KEY is missing. Put it in .env or export it first.")

    args = parse_args()
    result = synthesize(
        text=args.text,
        output_path=Path(args.output),
        api_key=api_key,
        resource_id=args.resource_id,
        speaker=args.speaker,
        sample_rate=args.sample_rate,
        audio_format=args.audio_format,
        uid=args.uid,
        model=args.model,
        timeout=args.timeout,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
