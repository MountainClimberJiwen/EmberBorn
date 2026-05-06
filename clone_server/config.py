import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOTENV_PATH = ROOT / ".env"


def _resolve_path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


_load_dotenv(DOTENV_PATH)

OUTDIR = _resolve_path(_env("OUTPUT_DIR", "output"))
OUTDIR.mkdir(parents=True, exist_ok=True)
PUBLIC_DIR = _resolve_path(_env("PUBLIC_DIR", "public"))

DEFAULT_REF = _resolve_path(_env("REFERENCE_AUDIO", "assets/reference.wav"))

# Optional local OpenVoice dependency. Keep this directory outside git.
OPENVOICE_ROOT = _resolve_path(_env("OPENVOICE_ROOT", "external/OpenVoice"))
OPENVOICE_CHECKPOINT_DIR = _resolve_path(
    _env("OPENVOICE_CHECKPOINT_DIR", str(OPENVOICE_ROOT / "checkpoints_v2"))
)

DEFAULT_LLM_PROVIDER = _env("LLM_PROVIDER", "external")
DEFAULT_OLLAMA_HOST = _env("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = _env("OLLAMA_MODEL", "qwen3-vl:8b")
DEFAULT_EXTERNAL_LLM_HOST = _env("EXTERNAL_LLM_HOST", "")
DEFAULT_EXTERNAL_LLM_MODEL = _env("EXTERNAL_LLM_MODEL", "")
DEFAULT_EXTERNAL_LLM_API_KEY = _env("EXTERNAL_LLM_API_KEY", "")

DEFAULT_STT_PROVIDER = _env("STT_PROVIDER", "local")
DEFAULT_EXTERNAL_STT_HOST = _env("EXTERNAL_STT_HOST", "")
DEFAULT_EXTERNAL_STT_MODEL = _env("EXTERNAL_STT_MODEL", "")
DEFAULT_EXTERNAL_STT_API_KEY = _env("EXTERNAL_STT_API_KEY", "")

DEFAULT_TTS_PROVIDER = _env("TTS_PROVIDER", "local")
DEFAULT_EXTERNAL_TTS_HOST = _env("EXTERNAL_TTS_HOST", "")
DEFAULT_EXTERNAL_TTS_MODEL = _env("EXTERNAL_TTS_MODEL", "")
DEFAULT_EXTERNAL_TTS_API_KEY = _env("EXTERNAL_TTS_API_KEY", "")
DEFAULT_EXTERNAL_TTS_VOICE = _env("EXTERNAL_TTS_VOICE", "alloy")

# Volc production pipeline defaults
VOLC_ASR_WS_URL = _env("VOLC_ASR_WS_URL", "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async")
VOLC_APP_KEY = _env("VOLC_APP_KEY", "")
VOLC_ACCESS_KEY = _env("VOLC_ACCESS_KEY", "")
VOLC_ASR_RESOURCE_ID = _env("VOLC_ASR_RESOURCE_ID", "volc.seedasr.sauc.duration")
VOLC_LLM_BASE_URL = _env("VOLC_LLM_BASE_URL", "")
VOLC_LLM_MODEL = _env("VOLC_LLM_MODEL", "")
VOLC_LLM_API_KEY = _env("VOLC_LLM_API_KEY", "")
VOLC_TTS_APPID = _env("VOLC_TTS_APPID", "")
VOLC_TTS_AUTHORIZATION = _env("VOLC_TTS_AUTHORIZATION", "")
VOLC_TTS_RESOURCE_ID = _env("VOLC_TTS_RESOURCE_ID", "")
VOLC_TTS_VOICE_TYPE = _env("VOLC_TTS_VOICE_TYPE", "BV701_streaming")
VOLC_TTS_FORMAT = _env("VOLC_TTS_FORMAT", "mp3")

DB_PATH = OUTDIR / "session_store.sqlite3"
REF_CLEAN = OUTDIR / "zby_ref_clean.wav"
SENTENCE_END_RE = re.compile(r"[。！？!?.,，]\s*$")
