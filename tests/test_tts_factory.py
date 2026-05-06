import os
import unittest

from server.tts.doubao_tts import DoubaoTTSProvider
from server.tts.factory import create_tts_provider


class TestTTSFactory(unittest.TestCase):
    def setUp(self):
        self._orig_env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_doubao_tts_method_uses_env_config(self):
        os.environ["DOUBAO_TTS_API_KEY"] = "test-key"
        os.environ["DOUBAO_TTS_RESOURCE_ID"] = "test-resource"
        os.environ["DOUBAO_TTS_SPEAKER"] = "test-speaker"
        os.environ["DOUBAO_TTS_SAMPLE_RATE"] = "24000"
        os.environ["DOUBAO_TTS_AUDIO_FORMAT"] = "mp3"

        provider = create_tts_provider(
            method="doubao_tts",
            reference="/unused.wav",
            tau=0.15,
            speed=0.96,
        )

        self.assertIsInstance(provider, DoubaoTTSProvider)
        self.assertEqual(provider.api_key, "test-key")
        self.assertEqual(provider.resource_id, "test-resource")
        self.assertEqual(provider.speaker, "test-speaker")
        self.assertEqual(provider.sample_rate, 24000)
        self.assertEqual(provider.audio_format, "mp3")
        self.assertEqual(provider.prewarm(), (True, "ok"))

    def test_doubao_tts_prewarm_requires_api_key(self):
        os.environ.pop("DOUBAO_TTS_API_KEY", None)
        os.environ.pop("VOLC_TTS_API_KEY", None)

        provider = create_tts_provider(
            method="doubao_tts",
            reference="/unused.wav",
            tau=0.15,
            speed=0.96,
        )
        ok, msg = provider.prewarm()

        self.assertFalse(ok)
        self.assertIn("API_KEY", msg or "")

    def test_doubao_tts_ignores_placeholder_env_values(self):
        os.environ["DOUBAO_TTS_API_KEY"] = "test-key"
        os.environ["VOLC_TTS_RESOURCE_ID"] = "your-volc-tts-resource-id"

        provider = create_tts_provider(
            method="doubao_tts",
            reference="/unused.wav",
            tau=0.15,
            speed=0.96,
        )

        self.assertEqual(provider.resource_id, "seed-tts-1.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
