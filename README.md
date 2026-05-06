# OpenVoice Run

Backend service for low-latency voice interaction:

- FastAPI WebSocket voice clone pipeline in `clone_server/`
- UDP audio server and WebSocket bridge in `server/`
- Browser test client in `public/`
- Local probes and service scripts in `scripts/`

Generated audio, logs, local model files, third-party demos, and secrets are intentionally excluded from Git.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with provider credentials and local paths. Do not commit `.env`.

## Run

FastAPI clone service:

```bash
python scripts/stream_clone_server.py
```

UDP bridge stack:

```bash
./scripts/start_services.sh start
```

Test page:

```bash
python scripts/serve_ws_test_client.py --host 127.0.0.1 --port 8020
```

## Optional Local OpenVoice

The public repository does not vendor OpenVoice code, checkpoints, or generated assets. For local OpenVoice TTS, keep the external checkout under an ignored path and configure:

```bash
OPENVOICE_ROOT=external/OpenVoice
OPENVOICE_CHECKPOINT_DIR=external/OpenVoice/checkpoints_v2
REFERENCE_AUDIO=assets/reference.wav
TTS_METHOD=openvoice_local
```

Use external/Doubao providers when you do not want local OpenVoice dependencies.
