import base64
import os
import subprocess
import tempfile
from pathlib import Path


def run(cmd: list[str], capture: bool = False) -> bytes | None:
    if capture:
        out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return out.stdout
    subprocess.run(cmd, check=True)
    return None


def write_audio_b64_to_file(audio_b64: str, audio_format: str = "wav") -> Path:
    raw = base64.b64decode(audio_b64)
    suffix = "." + audio_format.strip(".").lower()
    fd, p = tempfile.mkstemp(prefix="ov_in_", suffix=suffix)
    os.close(fd)
    path = Path(p)
    path.write_bytes(raw)
    return path


def slice_audio_head(audio_path: Path, seconds: float = 3.0) -> Path:
    fd, p = tempfile.mkstemp(prefix="ov_in_head_", suffix=".wav")
    os.close(fd)
    out = Path(p)
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(audio_path),
        "-t", str(seconds), "-ac", "1", "-ar", "16000", str(out),
    ])
    return out
