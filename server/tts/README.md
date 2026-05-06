# TTS Providers

`server/tts` defines the provider interface used by `server/udp_server.py`.

Supported `TTS_METHOD` values:

- `openvoice_local`: optional local OpenVoice checkout plus checkpoints.
- `gpt_sovits`: GPT-SoVITS HTTP API.
- `doubao_tts`: Doubao/Volcengine TTS API.

The service reads `.env` from the repository root. Runtime audio and logs are written to `output/`, which is ignored by Git.

## Local OpenVoice

Keep OpenVoice code and model files outside the public tree, then point the service at them:

```bash
OPENVOICE_ROOT=external/OpenVoice
OPENVOICE_CHECKPOINT_DIR=external/OpenVoice/checkpoints_v2
REFERENCE_AUDIO=assets/reference.wav
TTS_METHOD=openvoice_local
```

## Doubao TTS

```bash
TTS_METHOD=doubao_tts
DOUBAO_TTS_API_KEY=
DOUBAO_TTS_RESOURCE_ID=seed-tts-1.0
DOUBAO_TTS_SPEAKER=zh_female_wenroushunv_mars_bigtts
DOUBAO_TTS_AUDIO_FORMAT=mp3
```

Quick test:

```bash
python server/tts/provider_tts_example.py \
  --method doubao_tts \
  --text "请问有什么我可以帮到你的吗" \
  --output output/provider_tts_doubao.mp3
```
