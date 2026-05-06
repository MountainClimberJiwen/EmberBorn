from __future__ import annotations

import json
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from clone_server.providers.common import run
from server.tts.base import TTSProvider


class GPTSoVITSAPITTSProvider(TTSProvider):
    def __init__(
        self,
        api_base: str,
        reference: str,
        prompt_text: str,
        prompt_lang: str = "en",
        text_lang: str = "zh",
        text_split_method: str = "cut0",
        speed_factor: float = 1.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.reference = Path(reference).expanduser().resolve()
        self.prompt_text = prompt_text
        self.prompt_lang = prompt_lang
        self.text_lang = text_lang
        self.text_split_method = text_split_method
        self.speed_factor = float(speed_factor)

    def prewarm(self) -> tuple[bool, str | None]:
        if not self.reference.exists():
            return False, f"reference_not_found: {self.reference}"
        if not self.prompt_text.strip():
            return False, "prompt_text_empty"
        try:
            req = urllib.request.Request(f"{self.api_base}/control?command=pause", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                _ = resp.read()
            return True, "ok"
        except Exception as e:
            # API can still work if /control is not exposed; keep as warning style.
            return False, f"api_not_ready: {e}"

    def synthesize_sentence_mp3(self, sentence: str) -> bytes:
        sentence = (sentence or "").strip()
        if not sentence:
            return b""
        params = {
            "text": sentence,
            "text_lang": self.text_lang,
            "ref_audio_path": str(self.reference),
            "prompt_lang": self.prompt_lang,
            "prompt_text": self.prompt_text,
            "text_split_method": self.text_split_method,
            "batch_size": "1",
            "speed_factor": str(self.speed_factor),
            "media_type": "wav",
        }
        url = f"{self.api_base}/tts?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read()
            code = resp.getcode()
        if code != 200:
            raise RuntimeError(f"gpt_sovits_http_{code}")
        # Some errors are returned in JSON body with 200.
        if body.startswith(b"{"):
            try:
                err = json.loads(body.decode("utf-8", errors="ignore"))
                if isinstance(err, dict) and err.get("message") == "tts failed":
                    raise RuntimeError(f"gpt_sovits_error: {err.get('Exception')}")
            except json.JSONDecodeError:
                pass
        return _wav_bytes_to_mp3(body)


def _wav_bytes_to_mp3(wav_bytes: bytes) -> bytes:
    if not wav_bytes:
        return b""
    with tempfile.TemporaryDirectory(prefix="gsv_tts_") as td:
        td_path = Path(td)
        in_wav = td_path / "in.wav"
        in_wav.write_bytes(wav_bytes)
        mp3 = run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(in_wav),
                "-codec:a",
                "libmp3lame",
                "-q:a",
                "2",
                "-f",
                "mp3",
                "pipe:1",
            ],
            capture=True,
        )
        return mp3 or b""
