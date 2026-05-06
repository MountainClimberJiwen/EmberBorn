import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from threading import Lock

from ..config import OPENVOICE_CHECKPOINT_DIR, OPENVOICE_ROOT, REF_CLEAN
from ..schemas import CloneRequest, TTSConfig
from .common import run

# Prefer shared user cache (~/.cache/huggingface) and allow env override.
_hf_home_default = (Path.home() / ".cache" / "huggingface").resolve()
_hf_home = Path(os.environ.get("HF_HOME", str(_hf_home_default)))
_hf_hub = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", str((_hf_home / "hub").resolve())))
_hf_transformers = Path(os.environ.get("TRANSFORMERS_CACHE", str((_hf_home / "transformers").resolve())))
_hf_hub.mkdir(parents=True, exist_ok=True)
_hf_transformers.mkdir(parents=True, exist_ok=True)
# Force a single cache location for server consistency.
os.environ["HF_HOME"] = str(_hf_home)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(_hf_hub)
os.environ["TRANSFORMERS_CACHE"] = str(_hf_transformers)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "2"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
# Strict offline mode: only read local cache.
os.environ["HF_HUB_OFFLINE"] = "1"

model_lock = Lock()
_tts = None
_converter = None
_src_se = None
_tgt_se = None
_ref_path = None
_melo_zh_repo_dir = _hf_hub / "models--myshell-ai--MeloTTS-Chinese"
_hfl_zh_bert_repo_dir = _hf_hub / "models--hfl--chinese-roberta-wwm-ext-large"
_patched_local_zh_bert = False


def preprocess_reference(ref_audio: Path) -> Path:
    tmp = REF_CLEAN.parent / "zby_ref_24k.wav"
    mode = os.environ.get("TTS_REF_PREPROCESS", "light").strip().lower()
    # Stage 1: keep a stable mono 24k reference base.
    run(["ffmpeg", "-y", "-i", str(ref_audio), "-ac", "1", "-ar", "24000", str(tmp)])
    if mode in ("none", "off", "raw"):
        # Maximum timbre preservation: only resample/channel convert.
        run(["ffmpeg", "-y", "-i", str(tmp), "-ac", "1", "-ar", "24000", str(REF_CLEAN)])
        return REF_CLEAN
    run([
        "ffmpeg", "-y", "-i", str(tmp),
        "-af",
        # Stage 2: light cleanup only; avoid heavy denoise/loudnorm that can shift timbre.
        "highpass=f=45,lowpass=f=7600,alimiter=limit=0.95",
        "-ac", "1",
        "-ar", "24000",
        str(REF_CLEAN),
    ])
    return REF_CLEAN


def _resolve_local_melo_zh_files() -> tuple[Path, Path]:
    """Resolve local cached Melo ZH files without any network probing."""
    snap_root = _melo_zh_repo_dir / "snapshots"
    if not snap_root.exists():
        raise RuntimeError(
            f"melo_cache_missing: snapshots dir not found: {snap_root}. "
            "required files: config.json, checkpoint.pth"
        )
    snapshots = sorted([p for p in snap_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    if not snapshots:
        raise RuntimeError(
            f"melo_cache_missing: no snapshots under {snap_root}. "
            "required files: config.json, checkpoint.pth"
        )
    for snap in snapshots:
        config_path = snap / "config.json"
        ckpt_path = snap / "checkpoint.pth"
        if config_path.exists() and ckpt_path.exists():
            return config_path, ckpt_path
    raise RuntimeError(
        f"melo_cache_incomplete: no snapshot has both config.json and checkpoint.pth under {snap_root}"
    )


def _resolve_local_hfl_zh_bert_dir() -> Path:
    snap_root = _hfl_zh_bert_repo_dir / "snapshots"
    if not snap_root.exists():
        raise RuntimeError(
            f"hfl_bert_cache_missing: snapshots dir not found: {snap_root}. "
            "required files: config.json, pytorch_model.bin, tokenizer.json, vocab.txt"
        )
    snapshots = sorted([p for p in snap_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    for snap in snapshots:
        required = [
            snap / "config.json",
            snap / "pytorch_model.bin",
            snap / "tokenizer.json",
            snap / "vocab.txt",
        ]
        if all(p.exists() for p in required):
            return snap
    raise RuntimeError(
        f"hfl_bert_cache_incomplete: no snapshot has required files under {snap_root}"
    )


def _patch_melo_chinese_bert_to_local(local_bert_dir: Path) -> None:
    global _patched_local_zh_bert
    if _patched_local_zh_bert:
        return
    import melo.text.chinese_bert as zh_bert  # type: ignore

    original_fn = zh_bert.get_bert_feature
    local_model_id = str(local_bert_dir)

    def _wrapped_get_bert_feature(text, word2ph, device=None, model_id='hfl/chinese-roberta-wwm-ext-large'):
        return original_fn(text, word2ph, device=device, model_id=local_model_id)

    zh_bert.get_bert_feature = _wrapped_get_bert_feature
    _patched_local_zh_bert = True


def _load_local_tts_dependencies():
    if OPENVOICE_ROOT.exists() and str(OPENVOICE_ROOT) not in sys.path:
        sys.path.insert(0, str(OPENVOICE_ROOT))
    try:
        import torch
        from melo.api import TTS
        from openvoice.api import ToneColorConverter
    except Exception as e:
        raise RuntimeError(
            "local_openvoice_dependencies_missing: install MeloTTS/OpenVoice or set "
            "TTS_PROVIDER to external/doubao_tts"
        ) from e
    return torch, TTS, ToneColorConverter


def ensure_local_tts_models(ref_audio: Path) -> None:
    global _tts, _converter, _src_se, _tgt_se, _ref_path
    torch, TTS, ToneColorConverter = _load_local_tts_dependencies()

    if _tts is None:
        local_bert_dir = _resolve_local_hfl_zh_bert_dir()
        _patch_melo_chinese_bert_to_local(local_bert_dir)
        config_path, ckpt_path = _resolve_local_melo_zh_files()
        _tts = TTS(
            language="ZH",
            device="cpu",
            use_hf=False,
            config_path=str(config_path),
            ckpt_path=str(ckpt_path),
        )
    if _converter is None:
        ckpt = OPENVOICE_CHECKPOINT_DIR / "converter"
        _converter = ToneColorConverter(str(ckpt / "config.json"), device="cpu")
        _converter.load_ckpt(str(ckpt / "checkpoint.pth"))
        _converter.watermark_model = None
    if _src_se is None:
        _src_se = torch.load(OPENVOICE_CHECKPOINT_DIR / "base_speakers" / "ses" / "zh.pth", map_location="cpu")

    if _ref_path != ref_audio.resolve() or _tgt_se is None:
        clean_wav = preprocess_reference(ref_audio)
        _tgt_se = _converter.extract_se([str(clean_wav)])
        _ref_path = ref_audio.resolve()


def local_sentence_mp3_bytes(sentence: str, tau: float, speed: float) -> bytes:
    assert _tts is not None and _converter is not None and _src_se is not None and _tgt_se is not None
    speaker_id = _tts.hps.data.spk2id["ZH"]

    with tempfile.TemporaryDirectory(prefix="ov_stream_") as td:
        td_path = Path(td)
        src_wav = td_path / "src.wav"
        out_wav = td_path / "out.wav"
        try:
            _tts.tts_to_file(sentence, speaker_id, str(src_wav), speed=speed, quiet=True)
        except AssertionError:
            safe = re.sub(r"[^\u4e00-\u9fff，。！？、；：,.!?]", "", sentence)
            safe = re.sub(r"[，。！？、；：,.!?]{2,}", "，", safe).strip("，。！？、；：,.!? ")
            safe = safe[:80] if safe else "好的"
            _tts.tts_to_file(safe, speaker_id, str(src_wav), speed=speed, quiet=True)

        _converter.convert(audio_src_path=str(src_wav), src_se=_src_se, tgt_se=_tgt_se, output_path=str(out_wav), tau=tau, message="stream")
        mp3 = run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(out_wav),
            "-codec:a", "libmp3lame", "-q:a", "2", "-f", "mp3", "pipe:1",
        ], capture=True)
        return mp3 or b""


def external_tts_mp3_bytes(sentence: str, tts: TTSConfig, speed: float) -> bytes:
    if not tts.host:
        raise RuntimeError("external_tts_host_missing")
    if not tts.model:
        raise RuntimeError("external_tts_model_missing")

    payload = {
        "model": tts.model,
        "voice": tts.voice,
        "input": sentence,
        "speed": max(0.25, min(4.0, speed)),
        "format": "mp3",
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if tts.api_key:
        headers["Authorization"] = f"Bearer {tts.api_key}"

    req = urllib.request.Request(f"{tts.host.rstrip('/')}/v1/audio/speech", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.read()
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed external TTS at {tts.host}. ({e})") from e


def normalize_for_zh_tts(sentence: str) -> str:
    s = sentence.strip()
    if not s:
        return s
    if s.lower() == "hello":
        return "哈喽"
    # Keep punctuation and Chinese chars; remove markdown/noise chars only.
    s = re.sub(r"[`*_#~<>\[\]{}|]", " ", s)
    # For Chinese voice, ASCII snippets often hurt prosody; drop them instead of reading "英文".
    s = re.sub(r"[A-Za-z0-9_./:-]+", " ", s)
    s = re.sub(r"[^\u4e00-\u9fff，。！？、；：,.!?\s]", " ", s)
    # Normalize punctuation towards Chinese prosody.
    s = s.replace(",", "，").replace(".", "。").replace("?", "？").replace("!", "！")
    s = re.sub(r"[，。！？、；：]{2,}", "，", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:120] if s else "好的"


def tts_sentence_mp3_bytes(sentence: str, c: CloneRequest) -> bytes:
    provider = (c.tts.provider or "local").lower()
    if provider == "local":
        return local_sentence_mp3_bytes(sentence, c.tau, c.speed)
    if provider in ("external", "openai_compatible"):
        return external_tts_mp3_bytes(sentence, c.tts, c.speed)
    raise RuntimeError(f"unsupported_tts_provider: {provider}")
