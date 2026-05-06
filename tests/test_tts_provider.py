import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from clone_server.providers import tts as tts_mod
from clone_server.schemas import CloneRequest, LLMConfig, STTConfig, TTSConfig


class TestTTSProvider(unittest.TestCase):
    def setUp(self):
        self._orig_env = dict(os.environ)
        # reset module globals for isolated tests
        tts_mod._tts = None
        tts_mod._converter = None
        tts_mod._src_se = None
        tts_mod._tgt_se = None
        tts_mod._ref_path = None

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)

    def _build_req(self, provider: str) -> CloneRequest:
        return CloneRequest(
            text="",
            prompt="",
            input_audio_b64="",
            input_audio_format="wav",
            session_id=None,
            reset_session=False,
            voice_use_llm=True,
            tau=0.15,
            speed=0.9,
            chunk_chars=4,
            delay_ms=80,
            typing_delay_ms=120,
            reference=Path("/tmp/ref.wav"),
            llm=LLMConfig(),
            stt=STTConfig(),
            tts=TTSConfig(provider=provider, host="http://x", model="m", api_key="k", voice="v"),
        )

    def test_normalize_for_zh_tts(self):
        self.assertEqual(tts_mod.normalize_for_zh_tts("hello"), "哈喽")
        normalized = tts_mod.normalize_for_zh_tts("  hi @#$ 李白123 /abc  !!  ")
        self.assertIn("李白", normalized)
        self.assertNotIn("hi", normalized)
        self.assertNotIn("@", normalized)

    def test_tts_sentence_mp3_bytes_routes_local(self):
        req = self._build_req("local")
        with patch.object(tts_mod, "local_sentence_mp3_bytes", return_value=b"local") as local_fn:
            out = tts_mod.tts_sentence_mp3_bytes("你好", req)
        self.assertEqual(out, b"local")
        local_fn.assert_called_once_with("你好", 0.15, 0.9)

    def test_tts_sentence_mp3_bytes_routes_external(self):
        req = self._build_req("external")
        with patch.object(tts_mod, "external_tts_mp3_bytes", return_value=b"ext") as ext_fn:
            out = tts_mod.tts_sentence_mp3_bytes("你好", req)
        self.assertEqual(out, b"ext")
        ext_fn.assert_called_once()

    def test_tts_sentence_mp3_bytes_unsupported_provider(self):
        req = self._build_req("unknown")
        with self.assertRaises(RuntimeError):
            tts_mod.tts_sentence_mp3_bytes("你好", req)

    def test_external_tts_mp3_bytes_builds_request(self):
        cfg = TTSConfig(provider="external", host="http://example.com", model="m1", api_key="k1", voice="v1")

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b"mp3data"

        with patch("urllib.request.urlopen", return_value=_Resp()) as mocked_urlopen:
            out = tts_mod.external_tts_mp3_bytes("hi", cfg, speed=10.0)

        self.assertEqual(out, b"mp3data")
        req = mocked_urlopen.call_args[0][0]
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["speed"], 4.0)  # clamped
        self.assertEqual(req.headers.get("Authorization"), "Bearer k1")

    def test_ensure_local_tts_models_no_online_retry_when_missing_cache(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        first_err = Exception(
            "An error happened while trying to locate the file on the Hub and we cannot find the requested files in the local cache."
        )
        tts_cls = Mock()
        with patch.object(tts_mod, "_load_local_tts_dependencies", return_value=(object(), tts_cls, object())):
            with patch.object(tts_mod, "_resolve_local_hfl_zh_bert_dir", side_effect=first_err):
                with self.assertRaises(Exception):
                    tts_mod.ensure_local_tts_models(Path("/tmp/ref.wav"))
        self.assertEqual(tts_cls.call_count, 0)
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
