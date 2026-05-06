import base64
import json
import unittest
from unittest.mock import patch

from server.llm import doubao
from server.tts.doubao_tts import parse_response_lines


class FakeStreamResponse:
    def raise_for_status(self):
        pass

    def iter_lines(self, decode_unicode=False):
        self.decode_unicode = decode_unicode
        item = {"choices": [{"delta": {"content": "你好"}}]}
        yield f"data: {json.dumps(item, ensure_ascii=False)}".encode("utf-8")
        yield b"data: [DONE]"

    def close(self):
        pass


class FakeSession:
    def post(self, *args, **kwargs):
        return FakeStreamResponse()


class TestDoubaoEncoding(unittest.TestCase):
    def test_stream_decodes_utf8_bytes(self):
        with patch.dict("os.environ", {"DOUBAO_API_KEY": "test-key"}):
            with patch.object(doubao, "_session", return_value=FakeSession()):
                self.assertEqual("".join(doubao.chat_completion_stream("你是谁")), "你好")

    def test_tts_response_decodes_utf8_bytes(self):
        audio = base64.b64encode(b"mp3").decode("ascii")
        body = f'{{"data":"{audio}","sentence":{{"text":"你好"}}}}\n'.encode("utf-8")
        parsed = parse_response_lines(body)
        self.assertEqual(parsed["audio_bytes"], b"mp3")
        self.assertEqual(parsed["sentences"], ["你好"])


if __name__ == "__main__":
    unittest.main()
