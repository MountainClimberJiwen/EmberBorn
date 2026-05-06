import os

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .config import DEFAULT_REF, PUBLIC_DIR
from .pipeline import (
    resolve_text_delta_iter,
    stage_prepare_tts_models,
    stage_stt_if_needed,
    stage_stream_text_and_tts,
)
from .providers import ensure_local_tts_models, model_lock, normalize_for_zh_tts, tts_sentence_mp3_bytes
from .schemas import parse_clone_request
from .state import append_history, get_or_create_session, init_db, sessions_lock
from .volc_pipeline import run_production_pipeline

app = FastAPI(title="OpenVoice Streaming Clone")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True})


@app.get("/session/new")
def new_session() -> JSONResponse:
    s = get_or_create_session(None, reset=True)
    return JSONResponse({"session_id": s.session_id})


@app.get("/session/{session_id}")
def get_session(session_id: str) -> JSONResponse:
    s = get_or_create_session(session_id, reset=False)
    with sessions_lock():
        history = s.history[-20:]
    return JSONResponse({"session_id": s.session_id, "history": history})


@app.get("/clone/stream")
def clone_stream(
    text: str = Query(..., min_length=1),
    tau: float = Query(0.15, ge=0.05, le=0.6),
    speed: float = Query(0.96, ge=0.6, le=1.4),
    reference: str = Query(str(DEFAULT_REF)),
) -> StreamingResponse:
    c = parse_clone_request({"text": text, "tau": tau, "speed": speed, "reference": reference, "tts": {"provider": "local"}})
    if not c.reference.exists():
        return StreamingResponse(iter([b"reference file not found"]), media_type="text/plain", status_code=404)

    def _gen():
        with model_lock:
            ensure_local_tts_models(c.reference)
        for seg in [s.strip() for s in text.split("。") if s.strip()]:
            sentence = seg if seg.endswith("。") else seg + "。"
            if c.tts.provider == "local":
                with model_lock:
                    chunk = tts_sentence_mp3_bytes(normalize_for_zh_tts(sentence), c)
            else:
                chunk = tts_sentence_mp3_bytes(normalize_for_zh_tts(sentence), c)
            if chunk:
                yield chunk

    return StreamingResponse(_gen(), media_type="audio/mpeg")


@app.get("/client/test")
def client_test_page() -> FileResponse:
    return FileResponse(PUBLIC_DIR / "ws_test_client.html")


@app.post("/pipeline/production/volc")
def run_volc_pipeline(payload: dict) -> JSONResponse:
    audio_path = (payload.get("audio_path") or "").strip()
    if not audio_path:
        return JSONResponse({"ok": False, "error": "audio_path is required"}, status_code=400)
    try:
        result = run_production_pipeline(
            audio_path=audio_path,
            user_prompt=(payload.get("system_prompt") or "").strip() or None,
            output_path=(payload.get("output_path") or "").strip() or None,
        )
        return JSONResponse({"ok": True, **result})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e) or f"{type(e).__name__}"}, status_code=500)


@app.websocket("/clone/ws")
@app.websocket("/ws/stream-clone")
async def clone_ws(websocket: WebSocket):
    await websocket.accept()
    try:
        req = parse_clone_request(await websocket.receive_json())
        if not req.text and not req.prompt and not req.input_audio_b64:
            await websocket.send_json({"type": "error", "message": "text or prompt or input_audio_b64 is required"})
            return

        if req.input_audio_b64:
            req.text = ""
            req.prompt = ""
        elif req.prompt:
            req.text = ""

        session = get_or_create_session(req.session_id, reset=req.reset_session)
        if not req.reference.exists():
            await websocket.send_json({"type": "error", "message": f"reference file not found: {req.reference}"})
            return

        llm_enabled = bool(req.prompt or (req.input_audio_b64 and req.voice_use_llm))
        await websocket.send_json(
            {
                "type": "start",
                "tau": req.tau,
                "speed": req.speed,
                "reference": str(req.reference),
                "session_id": session.session_id,
                "llm": {
                    "provider": req.llm.provider if llm_enabled else "direct_text",
                    "host": req.llm.host if llm_enabled else None,
                    "model": req.llm.model if llm_enabled else None,
                },
                "stt": {"provider": req.stt.provider, "model": req.stt.model},
                "tts": {"provider": req.tts.provider, "model": req.tts.model, "voice": req.tts.voice},
            }
        )

        await stage_prepare_tts_models(websocket, req)
        text, prompt = await stage_stt_if_needed(websocket, req)
        delta_iter, used_llm = resolve_text_delta_iter(session, req, text=text, prompt=prompt)
        full_text, seq_audio = await stage_stream_text_and_tts(websocket, req, delta_iter)

        await websocket.send_json(
            {
                "type": "done",
                "text_length": len(full_text),
                "audio_chunks": seq_audio,
                "session_id": session.session_id,
            }
        )
        if used_llm:
            append_history(session, "assistant", full_text)
    except WebSocketDisconnect:
        return
    except Exception as e:
        msg = str(e).strip() or f"{type(e).__name__}"
        await websocket.send_json({"type": "error", "message": msg})


def run_main() -> None:
    import uvicorn

    init_db()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8010"))
    uvicorn.run("clone_server.app:app", host=host, port=port, reload=False)
