# Public Repository Notes

This repository is structured so the first level shows the backend service code only.

Committed:

- `clone_server/`: FastAPI clone pipeline.
- `server/`: UDP server, bridge, and provider adapters.
- `public/`: browser test page.
- `scripts/`: service launchers and probes.
- `tests/`: regression tests.

Ignored:

- `.env` and other local credentials.
- `output/`, generated audio, logs, SQLite state, and temporary media.
- local virtual environments, caches, IDE files, and OS metadata.
- `OpenVoice/`, `external/`, Volcengine demo projects, checkpoints, and other third-party/local tooling.

For a public GitHub push, use a clean branch that contains only the sanitized tree, not the earlier local development history.
