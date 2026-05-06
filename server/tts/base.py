from __future__ import annotations

from abc import ABC, abstractmethod


class TTSProvider(ABC):
    @abstractmethod
    def prewarm(self) -> tuple[bool, str | None]:
        """Load/check runtime requirements."""

    @abstractmethod
    def synthesize_sentence_mp3(self, sentence: str) -> bytes:
        """Synthesize one sentence to MP3 bytes."""

    def synthesize_text_mp3(self, text: str) -> bytes:
        text = (text or "").strip()
        if not text:
            return b""
        return self.synthesize_sentence_mp3(text)
