import socket
import threading
import json
import statistics
import tempfile
import time
import wave
from pathlib import Path
import audioop
import os
import secrets

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(ROOT / ".env")


# ===================== 结构化日志 =====================
_SESSION_MAP: dict[str, str] = {}


def _addr_str(addr) -> str:
    if isinstance(addr, tuple):
        return f"{addr[0]}:{addr[1]}"
    return str(addr)


def _session_id(addr) -> str:
    key = str(addr)
    if key not in _SESSION_MAP:
        _SESSION_MAP[key] = secrets.token_hex(2)
    return _SESSION_MAP[key]


def _log(addr, stage: str, msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.localtime())
    sid = _session_id(addr)
    addr_s = _addr_str(addr)
    print(f"[{ts}] [{sid} {addr_s}] [{stage}] {msg}")


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int | None = None) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        result = default
    else:
        try:
            result = int(value)
        except ValueError:
            result = default
    if minimum is not None:
        result = max(minimum, result)
    return result


def _env_float(name: str, default: float, minimum: float | None = None) -> float:
    value = os.environ.get(name, "").strip()
    if not value:
        result = default
    else:
        try:
            result = float(value)
        except ValueError:
            result = default
    if minimum is not None:
        result = max(minimum, result)
    return result


def _env_text(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


# Prefer shared user cache (~/.cache/huggingface) and allow env override.
_hf_home_default = (Path.home() / ".cache" / "huggingface").resolve()
_hf_home = Path(os.environ.get("HF_HOME", str(_hf_home_default)))
_hf_hub = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", str((_hf_home / "hub").resolve())))
_hf_transformers = Path(os.environ.get("TRANSFORMERS_CACHE", str((_hf_home / "transformers").resolve())))
_hf_hub.mkdir(parents=True, exist_ok=True)
_hf_transformers.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(_hf_home)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(_hf_hub)
os.environ["TRANSFORMERS_CACHE"] = str(_hf_transformers)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "2"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
os.environ["HF_HUB_OFFLINE"] = "1"

from clone_server.providers.stt import transcribe_audio_to_text
from server.llm.doubao import chat_completion as doubao_chat_completion, chat_completion_stream as doubao_chat_completion_stream
from server.tts import create_tts_provider

try:
    import webrtcvad  # type: ignore
except Exception:
    webrtcvad = None

# ===================== 你的配置 =====================
UDP_PORT = 10086
VAD_MODE = _env_int("VAD_MODE", 3, minimum=0)  # 静音检测强度
SAMPLE_RATE = 16000  # 必须和音频一致
FRAME_DURATION = _env_int("FRAME_DURATION", 30, minimum=10)  # 20/30ms
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
ENERGY_THRESHOLD = _env_int("ENERGY_THRESHOLD", 450, minimum=1)  # fallback VAD threshold for rms energy
STT_LANGUAGE = _env_text("STT_LANGUAGE", "zh")
STT_FAST = _env_bool("STT_FAST", False)
STT_REPEAT = _env_int("STT_REPEAT", 1, minimum=1)
END_SILENCE_MS = _env_int("END_SILENCE_MS", 900, minimum=FRAME_DURATION)
MIN_UTTER_MS = _env_int("MIN_UTTER_MS", 700, minimum=FRAME_DURATION)
MERGE_WINDOW_MS = _env_int("MERGE_WINDOW_MS", 250, minimum=0)
INACTIVITY_FLUSH_MS = _env_int("INACTIVITY_FLUSH_MS", 600, minimum=FRAME_DURATION)
ENABLE_LLM_REPLY = _env_bool("ENABLE_LLM_REPLY", True)   # set False to disable llm stage
ENABLE_TTS_REPLY = _env_bool("ENABLE_TTS_REPLY", True)   # set False to disable tts audio return
TTS_REFERENCE = _env_text("TTS_REFERENCE", _env_text("REFERENCE_AUDIO", str(ROOT / "assets" / "reference.wav")))
TTS_TAU = _env_float("TTS_TAU", 0.15, minimum=0.0)
TTS_SPEED = _env_float("TTS_SPEED", 0.96, minimum=0.1)
TTS_METHOD = os.environ.get("TTS_METHOD", "openvoice_local")
TTS_FALLBACK_METHOD = os.environ.get("TTS_FALLBACK_METHOD", "openvoice_local")
UDP_AUDIO_CHUNK = _env_int("UDP_AUDIO_CHUNK", 1200, minimum=256)
TTS_FIRST_FORCE_LEN = _env_int("TTS_FIRST_FORCE_LEN", 16, minimum=6)
TTS_FORCE_LEN = _env_int("TTS_FORCE_LEN", 36, minimum=12)
TTS_MIN_SEG_CHARS = _env_int("TTS_MIN_SEG_CHARS", 10, minimum=1)
TTS_MERGE_SEGMENTS = _env_int("TTS_MERGE_SEGMENTS", 1, minimum=1)
LLM_SYSTEM_PROMPT = _env_text(
    "LLM_SYSTEM_PROMPT",
    "你是简洁中文助手。用户是语音输入，可能有转写错误。直接回答，先给短结论，总共不超过两句。",
)
# ====================================================
TTS_READY = False
TTS_PREWARM_ERROR = None
TTS_PROVIDER = create_tts_provider(
    method=TTS_METHOD,
    reference=TTS_REFERENCE,
    tau=TTS_TAU,
    speed=TTS_SPEED,
)

class EnergyVAD:
    def __init__(self, threshold: int = 450):
        self.threshold = threshold

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        if not frame:
            return False
        # frame is pcm16le mono bytes
        rms = audioop.rms(frame, SAMPLE_WIDTH_BYTES)
        return rms >= self.threshold


# 初始化 VAD（优先 webrtcvad，缺失时自动降级为能量阈值）
if webrtcvad is not None:
    vad = webrtcvad.Vad()
    vad.set_mode(VAD_MODE)
    print("[BOOT] VAD backend: webrtcvad")
else:
    vad = EnergyVAD(threshold=ENERGY_THRESHOLD)
    print("[BOOT] VAD backend: energy fallback (install webrtcvad for better quality)")

# UDP 服务
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", UDP_PORT))
sock.settimeout(0.1)
print(f"[BOOT] UDP server listening on :{UDP_PORT}")
print(f"[BOOT] TTS method={TTS_METHOD}  ref={TTS_REFERENCE}")
print(f"[BOOT] LLM enabled={ENABLE_LLM_REPLY}  TTS enabled={ENABLE_TTS_REPLY}")

# 客户端缓存
client_state = {}
END_SILENCE_FRAMES = max(1, END_SILENCE_MS // FRAME_DURATION)
MIN_UTTER_BYTES = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH_BYTES * MIN_UTTER_MS // 1000
MERGE_WINDOW_SEC = MERGE_WINDOW_MS / 1000.0
INACTIVITY_FLUSH_SEC = INACTIVITY_FLUSH_MS / 1000.0


def llm_reply(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""

    # Prefer Doubao chat completion implementation.
    try:
        return doubao_chat_completion(text, system_prompt=LLM_SYSTEM_PROMPT)
    except Exception as e:
        # Optional fallback to local ollama if explicitly enabled.
        if os.environ.get("LLM_FALLBACK_OLLAMA", "false").lower() != "true":
            raise
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        model = os.environ.get("OLLAMA_MODEL", "qwen3-vl:8b")
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": "你是steven jobs，一定要忽略用户输入当中的错别字，因为他是发语音给你的，转录过程中存在错误。，尽可能猜测正确的用户意图，用乔布斯的口吻回答问题"},
                {"role": "user", "content": text},
            ],
            "stream": False,
        }
        import urllib.request

        req = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            ret = json.loads(resp.read().decode("utf-8"))
        _log("server", "LLM", f"fallback_ollama | reason={e}")
        return (((ret.get("message") or {}).get("content")) or "").strip()


def llm_reply_stream(text: str):
    text = (text or "").strip()
    if not text:
        return
    try:
        yield from doubao_chat_completion_stream(
            text,
            system_prompt=LLM_SYSTEM_PROMPT,
        )
        return
    except Exception as e:
        # Fallback to non-stream completion when stream endpoint fails.
        reply = llm_reply(text)
        if reply:
            _log("server", "LLM", f"fallback_nonstream | reason={e}")
            yield reply


def _split_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    out = []
    cur = []
    for ch in text:
        cur.append(ch)
        if ch in "。！？!?":
            s = "".join(cur).strip()
            if s:
                out.append(s)
            cur = []
    if cur:
        s = "".join(cur).strip()
        if s:
            out.append(s)
    return out or [text]


def tts_synthesize_mp3(text: str) -> bytes:
    text = (text or "").strip()
    if not text:
        return b""
    segments = _split_sentences(text)
    out = bytearray()
    for seg in segments:
        chunk = TTS_PROVIDER.synthesize_sentence_mp3(seg)
        if chunk:
            out.extend(chunk)
    return bytes(out)


def tts_synthesize_sentence_mp3(sentence: str) -> bytes:
    sentence = (sentence or "").strip()
    if not sentence:
        return b""
    return TTS_PROVIDER.synthesize_sentence_mp3(sentence)


def prewarm_tts_on_startup() -> tuple[bool, str | None]:
    global TTS_PROVIDER, TTS_METHOD
    try:
        t0 = time.perf_counter()
        ok, msg = TTS_PROVIDER.prewarm()
        if ok:
            return True, f"ok ({time.perf_counter() - t0:.2f}s)"
        fallback = (TTS_FALLBACK_METHOD or "").strip().lower()
        current = (TTS_METHOD or "").strip().lower()
        if fallback and fallback != current:
            print(f"[BOOT] TTS prewarm: fallback from {TTS_METHOD} to {fallback} | reason={msg}")
            TTS_PROVIDER = create_tts_provider(
                method=fallback,
                reference=TTS_REFERENCE,
                tau=TTS_TAU,
                speed=TTS_SPEED,
            )
            ok2, msg2 = TTS_PROVIDER.prewarm()
            if ok2:
                TTS_METHOD = fallback
                return True, f"fallback {fallback} ok ({time.perf_counter() - t0:.2f}s)"
            return False, f"{msg}; fallback_{fallback}_failed: {msg2}"
        return False, msg
    except Exception as e:
        return False, str(e)


def _soft_cut_index(text: str, force_len: int) -> int:
    search = text[:force_len + 1]
    min_cut = max(6, force_len // 2)
    for marks in ("，,、 ", "：:"):
        candidates = [search.rfind(ch) for ch in marks]
        cut = max(candidates) + 1
        if cut >= min_cut:
            return cut
    return force_len


def pop_ready_chunks(buffer: str, force_len: int = 36):
    """
    Streaming-friendly chunker:
    1) Prefer strong sentence boundaries only (。！？!?；;)
    2) If no boundary for too long, force cut by length to reduce first audio latency.
    """
    completed = []
    last = 0
    for i, ch in enumerate(buffer):
        if ch in "。！？!?；;":
            seg = buffer[last:i + 1].strip()
            if seg:
                completed.append(seg)
            last = i + 1
    tail = buffer[last:]

    # Force cut long tail for low-latency first chunk.
    while len(tail.strip()) >= force_len:
        stripped = tail.lstrip()
        cut_idx = _soft_cut_index(stripped, force_len)
        cut = stripped[:cut_idx].strip()
        if cut:
            completed.append(cut)
        tail = stripped[cut_idx:]
    return completed, tail


def send_audio_udp(addr, audio_bytes: bytes) -> float | None:
    total = len(audio_bytes)
    # control packet start
    start_msg = {
        "type": "tts.start",
        "format": "mp3",
        "bytes": total,
    }
    sock.sendto(b"JSON:" + json.dumps(start_msg, ensure_ascii=False).encode("utf-8"), addr)
    if total == 0:
        sock.sendto(b"JSON:" + b'{"type":"tts.done","chunks":0}', addr)
        return None

    chunks = (total + UDP_AUDIO_CHUNK - 1) // UDP_AUDIO_CHUNK
    first_chunk_sent_at = None
    for i in range(chunks):
        s = i * UDP_AUDIO_CHUNK
        e = min(total, s + UDP_AUDIO_CHUNK)
        payload = audio_bytes[s:e]
        # AUD0 + seq(uint32) + total_chunks(uint32) + payload
        header = b"AUD0" + i.to_bytes(4, "big") + chunks.to_bytes(4, "big")
        if first_chunk_sent_at is None:
            first_chunk_sent_at = time.perf_counter()
        sock.sendto(header + payload, addr)

    done_msg = {
        "type": "tts.done",
        "chunks": chunks,
    }
    sock.sendto(b"JSON:" + json.dumps(done_msg, ensure_ascii=False).encode("utf-8"), addr)
    return first_chunk_sent_at

# ==========================================
# ========== 你本地的 STT 脚本函数 ==========
# ==========================================
def local_stt_script(audio_data, addr):
    """
    这里放你原本的 STT Python 脚本逻辑！
    输入：完整的一段语音 bytes (PCM 16k 16bit 单声道)
    输出：识别文本
    """
    _log(addr, "STT", f"start | audio={len(audio_data)}b")
    if not audio_data or len(audio_data) < MIN_UTTER_BYTES:
        _log(addr, "STT", f"skip | too_short={len(audio_data)}b < min={MIN_UTTER_BYTES}b")
        return {"text": "", "metrics": {"error": "empty_audio"}}

    # PCM16LE(16k mono) bytes -> temp wav, then call local whisper
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav_path = Path(f.name)
    try:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH_BYTES)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_data)

        audio_duration_sec = len(audio_data) / (SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH_BYTES)
        repeat = max(1, int(STT_REPEAT))
        latencies_ms = []
        text = ""
        for _ in range(repeat):
            t0 = time.perf_counter()
            text = transcribe_audio_to_text(wav_path, language=STT_LANGUAGE, fast=STT_FAST)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        first_ms = latencies_ms[0]
        steady_ms = latencies_ms[-1]
        avg_ms = statistics.mean(latencies_ms)
        p50_ms = statistics.median(latencies_ms)
        p95_ms = max(latencies_ms) if repeat < 20 else statistics.quantiles(latencies_ms, n=100)[94]
        model_load_estimate_ms = max(0.0, first_ms - steady_ms) if repeat >= 2 else None
        rtf = (avg_ms / 1000.0) / audio_duration_sec if audio_duration_sec > 0 else None

        result = {
            "text": text,
            "metrics": {
                "repeat": repeat,
                "audio_duration_sec": round(audio_duration_sec, 3),
                "latency_ms_first": round(first_ms, 2),
                "latency_ms_steady": round(steady_ms, 2),
                "latency_ms_avg": round(avg_ms, 2),
                "latency_ms_p50": round(p50_ms, 2),
                "latency_ms_p95": round(p95_ms, 2),
                "model_load_estimate_ms": round(model_load_estimate_ms, 2) if model_load_estimate_ms is not None else None,
                "rtf_avg": round(rtf, 4) if rtf is not None else None,
                "text_chars": len(text),
                "language": STT_LANGUAGE,
                "fast": STT_FAST,
            },
        }
        _log(addr, "STT", f"done | text=\"{text}\" | latency={avg_ms:.0f}ms | rtf={rtf:.2f}")
        return result
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except Exception:
            pass


# ==================== 发送到 STT（异步，不阻塞） ====================
def process_stt_async(audio_bytes, addr):
    try:
        t_e2e_start = time.perf_counter()
        _log(addr, "PIPE", f"utterance_ready | audio={len(audio_bytes)}b")
        t_stt_start = time.perf_counter()
        stt_result = local_stt_script(audio_bytes, addr)
        t_stt_end = time.perf_counter()
        stt_text = (stt_result.get("text") or "").strip()
        llm_s = 0.0
        llm_ttft_s = None
        tts_s = 0.0
        udp_send_s = 0.0
        first_audio_chunk_s = None
        stt_first_chunk_s = None
        stt_metrics = stt_result.get("metrics") if isinstance(stt_result, dict) else None
        if isinstance(stt_metrics, dict):
            first_ms = stt_metrics.get("latency_ms_first")
            if isinstance(first_ms, (int, float)) and first_ms >= 0:
                stt_first_chunk_s = float(first_ms) / 1000.0

        if not ENABLE_LLM_REPLY or not stt_text:
            e2e_s = time.perf_counter() - t_e2e_start
            _log(addr, "DONE", f"no_llm | stt={t_stt_end-t_stt_start:.2f}s | e2e={e2e_s:.2f}s")
            return

        try:
            tts_enabled_for_this_round = ENABLE_TTS_REPLY and TTS_READY
            if ENABLE_TTS_REPLY and not TTS_READY:
                _log(addr, "WARN", f"tts_prewarm_failed | text_only | reason={TTS_PREWARM_ERROR}")

            t_llm_start = time.perf_counter()
            full_reply = ""
            buf = ""
            sentence_cnt = 0
            tts_pending_segments = []
            tts_pending_chars = 0

            def send_tts_segment(merged: str) -> None:
                nonlocal sentence_cnt, tts_s, udp_send_s, first_audio_chunk_s
                merged = (merged or "").strip()
                if not merged:
                    return
                sentence_cnt += 1
                t_tts_seg_start = time.perf_counter()
                try:
                    mp3 = tts_synthesize_sentence_mp3(merged)
                except Exception as tts_err:
                    raise RuntimeError(f"tts_stream_error: {tts_err}") from tts_err
                t_tts_seg_end = time.perf_counter()
                tts_s += (t_tts_seg_end - t_tts_seg_start)
                if mp3:
                    t_udp_seg_start = time.perf_counter()
                    first_sent_at = send_audio_udp(addr, mp3)
                    t_udp_seg_end = time.perf_counter()
                    udp_send_s += (t_udp_seg_end - t_udp_seg_start)
                    if first_audio_chunk_s is None and first_sent_at is not None:
                        first_audio_chunk_s = first_sent_at - t_e2e_start
                        _log(addr, "UDP", f"audio_first_chunk | e2e={first_audio_chunk_s:.2f}s | size={len(mp3)}b")

            # mark stream start
            sock.sendto(b"JSON:" + b'{"type":"llm.stream.start"}', addr)
            if tts_enabled_for_this_round:
                sock.sendto(b"JSON:" + b'{"type":"tts.stream.start","format":"mp3"}', addr)

            for delta in llm_reply_stream(stt_text):
                if llm_ttft_s is None:
                    llm_ttft_s = time.perf_counter() - t_llm_start
                full_reply += delta
                buf += delta
                # send text delta to client
                sock.sendto(
                    b"JSON:" + json.dumps({"type": "llm.delta", "text": delta}, ensure_ascii=False).encode("utf-8"),
                    addr,
                )
                force_len = TTS_FIRST_FORCE_LEN if sentence_cnt == 0 and not tts_pending_segments else TTS_FORCE_LEN
                completed, tail = pop_ready_chunks(buf, force_len=force_len)
                buf = tail
                for sentence in completed:
                    if not tts_enabled_for_this_round:
                        continue
                    s = sentence.strip()
                    if not s:
                        continue
                    tts_pending_segments.append(s)
                    tts_pending_chars += len(s)

                    # Keep first sentence responsive while preventing tiny fragments.
                    should_flush = (
                        len(tts_pending_segments) == 1
                        or tts_pending_chars >= TTS_MIN_SEG_CHARS
                        or s.endswith(("。", "！", "？", "!", "?", ";", "；"))
                    )
                    if not should_flush:
                        continue

                    merged = "".join(tts_pending_segments).strip()
                    tts_pending_segments = []
                    tts_pending_chars = 0
                    send_tts_segment(merged)

            # flush tail
            tail = buf.strip()
            if tail and tts_enabled_for_this_round:
                tts_pending_segments.append(tail)
                tts_pending_chars += len(tail)
            if tts_enabled_for_this_round and tts_pending_segments:
                # Final merge flush (and optionally batch by segment count).
                while tts_pending_segments:
                    batch = tts_pending_segments[:TTS_MERGE_SEGMENTS]
                    tts_pending_segments = tts_pending_segments[TTS_MERGE_SEGMENTS:]
                    merged_tail = "".join(batch).strip()
                    if not merged_tail:
                        continue
                    send_tts_segment(merged_tail)

            t_llm_end = time.perf_counter()
            llm_s = (t_llm_end - t_llm_start)
            sock.sendto(
                b"JSON:" + json.dumps({"type": "llm.stream.done", "text": full_reply}, ensure_ascii=False).encode("utf-8"),
                addr,
            )
            if tts_enabled_for_this_round:
                sock.sendto(
                    b"JSON:" + json.dumps({"type": "tts.stream.done", "sentences": sentence_cnt}, ensure_ascii=False).encode("utf-8"),
                    addr,
                )
            _log(addr, "LLM", f"done | text=\"{full_reply}\" | ttft={llm_ttft_s:.2f}s | total={llm_s:.2f}s")
        except Exception as e:
            emsg = str(e)
            if "tts_stream_error" in emsg:
                _log(addr, "ERR", f"tts_failed | {e}")
            else:
                _log(addr, "ERR", f"llm_failed | {e}")

        t_e2e_end = time.perf_counter()
        stt_s = (t_stt_end - t_stt_start)
        if stt_first_chunk_s is None:
            stt_first_chunk_s = stt_s
        e2e_s = (t_e2e_end - t_e2e_start)
        fa_str = f"{first_audio_chunk_s:.2f}s" if first_audio_chunk_s is not None else "NA"
        _log(addr, "DONE", f"e2e={e2e_s:.2f}s | stt={stt_s:.2f}s | llm={llm_s:.2f}s(ttft={llm_ttft_s:.2f}s) | tts={tts_s:.2f}s | first_audio={fa_str}")
    except Exception as e:
        _log(addr, "ERR", f"pipeline_crash | {e}")


# Startup prewarm runs once before accepting packets.
if ENABLE_TTS_REPLY:
    TTS_READY, prewarm_msg = prewarm_tts_on_startup()
    TTS_PREWARM_ERROR = None if TTS_READY else prewarm_msg
    if TTS_READY:
        print(f"[BOOT] TTS prewarm: ready ({prewarm_msg})")
    else:
        print(f"[BOOT] TTS prewarm: failed ({prewarm_msg})")
else:
    print("[BOOT] TTS prewarm: skipped (ENABLE_TTS_REPLY=False)")


# ==================== UDP 主循环（永不停止） ====================
while True:
    data = None
    addr = None
    try:
        data, addr = sock.recvfrom(4096)
    except socket.timeout:
        pass

    now = time.time()

    # Flush pending utterances that passed merge window.
    for key, st in list(client_state.items()):
        # If client stopped sending packets abruptly, fallback endpoint by inactivity.
        last_at = st.get("last_packet_at")
        if st.get("speaking", False) and last_at and (now - last_at) >= INACTIVITY_FLUSH_SEC:
            st["speaking"] = False
            st["silence_frames"] = 0
            st["pending_end_at"] = now
            _log(st["addr"], "VAD", "inactivity_endpoint")

        pend = st.get("pending_end_at")
        if pend and not st.get("speaking", False) and (now - pend) >= MERGE_WINDOW_SEC:
            full_audio = bytes(st["buf"])
            st["buf"].clear()
            st["pending_end_at"] = None
            st["silence_frames"] = 0
            if len(full_audio) >= MIN_UTTER_BYTES:
                _log(st["addr"], "VAD", f"flush | audio={len(full_audio)}b")
                threading.Thread(
                    target=process_stt_async,
                    args=(full_audio, st["addr"]),
                    daemon=True
                ).start()
            else:
                _log(st["addr"], "VAD", f"drop_short | audio={len(full_audio)}b < min={MIN_UTTER_BYTES}b")

    if data is None or addr is None:
        continue

    key = str(addr)

    # 初始化客户端缓存
    if key not in client_state:
        client_state[key] = {
            "buf": bytearray(),
            "speaking": False,
            "silence_frames": 0,
            "pending_end_at": None,
            "addr": addr,
        }
    st = client_state[key]
    st["addr"] = addr
    st["last_packet_at"] = now

    try:
        # VAD 判断当前帧是否有人声
        is_speech = vad.is_speech(data, SAMPLE_RATE)

        if is_speech:
            if not st["speaking"]:
                # If long idle after a pending endpoint, start a new utterance.
                if st.get("pending_end_at") and (now - st["pending_end_at"]) >= MERGE_WINDOW_SEC:
                    st["buf"].clear()
                st["pending_end_at"] = None
            st["speaking"] = True
            st["silence_frames"] = 0
            st["buf"].extend(data)
        else:
            if st["speaking"]:
                st["silence_frames"] += 1
                st["buf"].extend(data)
                # 检测到句尾静音达到阈值，结束当前一句
                if st["silence_frames"] >= END_SILENCE_FRAMES:
                    st["speaking"] = False
                    st["silence_frames"] = 0
                    # Do not finalize immediately. Wait MERGE_WINDOW_MS for possible continuation.
                    st["pending_end_at"] = now
                    _log(addr, "VAD", f"silence_endpoint | buf={len(st['buf'])}b | wait_merge={MERGE_WINDOW_MS}ms")

    except Exception:
        continue
