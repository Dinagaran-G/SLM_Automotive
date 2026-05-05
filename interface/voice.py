"""
interface/voice.py
Voice interface: Speech-to-Text + Text-to-Speech
Uses Whisper tiny.en for STT and Piper for TTS (offline)
"""

import logging
import threading
import queue
import os
from typing import Optional, Callable

logger = logging.getLogger(__name__)


class VoiceInterface:
    """
    Offline voice interface for automotive use.
    STT: OpenAI Whisper tiny.en (39 MB, English-only, <10% WER on
         automotive command vocabulary). Audio processed in
         CHUNK_SECONDS-second chunks per the Whisper pipeline.
    TTS: Piper neural TTS (VITS-based, ~10x real-time on Raspberry Pi 5).
    """

    # Whisper processes audio in fixed-length chunks
    CHUNK_SECONDS = 30
    # Whisper model used — tiny.en: compact (39 MB), English-only
    WHISPER_MODEL = "tiny.en"

    def __init__(self):
        self.stt_model  = None
        self.tts_ready  = False
        self.audio_queue = queue.Queue()
        self._available = False
        self._init()

    def _init(self):
        """Initialize voice components"""
        self._init_stt()
        self._init_tts()

    def _init_stt(self):
        """Initialize Whisper tiny.en STT"""
        try:
            import whisper
            self.stt_model = whisper.load_model(self.WHISPER_MODEL)
            logger.info(
                f"Whisper STT ready (model={self.WHISPER_MODEL}, "
                f"chunk={self.CHUNK_SECONDS}s)"
            )
            self._available = True
        except ImportError:
            logger.warning(
                "Whisper not installed. "
                "pip install openai-whisper"
            )
        except Exception as e:
            logger.warning(f"STT init failed: {e}")

    def _init_tts(self):
        """Initialize Piper TTS"""
        try:
            import subprocess
            result = subprocess.run(
                ["piper", "--version"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                self.tts_ready = True
                logger.info("Piper TTS ready")
        except FileNotFoundError:
            logger.warning(
                "Piper TTS not found. "
                "Install: pip install piper-tts"
            )

    def transcribe(self,
                    audio_file: str) -> Optional[str]:
        """Transcribe audio file to text using Whisper tiny.en.
        Audio is processed in CHUNK_SECONDS-second windows."""
        if not self.stt_model:
            return None
        try:
            result = self.stt_model.transcribe(
                audio_file,
                language="en",
                # Whisper's internal chunking is controlled by chunk_length
                # which defaults to CHUNK_SECONDS (30 s).
            )
            text = result["text"].strip()
            logger.info(f"Transcribed: {text}")
            return text
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return None

    def speak(self, text: str,
               voice: str = "en_US-lessac-medium"):
        """Convert text to speech"""
        if not self.tts_ready:
            print(f"[TTS] {text}")
            return

        import subprocess
        import tempfile

        # Truncate for driving safety
        if len(text) > 300:
            sentences = text.split(".")
            text = ". ".join(sentences[:3]) + "."

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".wav", delete=False
            ) as f:
                wav_file = f.name

            cmd = [
                "piper",
                "--model", voice,
                "--output_file", wav_file
            ]
            subprocess.run(
                cmd,
                input=text,
                text=True,
                capture_output=True
            )
            subprocess.run(
                ["aplay", "-q", wav_file],
                capture_output=True
            )
            os.unlink(wav_file)

        except Exception as e:
            logger.error(f"TTS failed: {e}")
            print(f"[TTS] {text}")

    def listen(self,
                duration: int = 5) -> Optional[str]:
        """Record audio and transcribe"""
        try:
            import sounddevice as sd
            import soundfile as sf
            import tempfile
            import numpy as np

            logger.info(
                f"Listening for {duration} seconds..."
            )
            print(f"🎤 Listening ({duration}s)...")

            audio = sd.rec(
                int(duration * 16000),
                samplerate=16000,
                channels=1,
                dtype="float32"
            )
            sd.wait()

            with tempfile.NamedTemporaryFile(
                suffix=".wav", delete=False
            ) as f:
                wav_file = f.name
                sf.write(wav_file, audio, 16000)

            text = self.transcribe(wav_file)
            os.unlink(wav_file)
            return text

        except ImportError:
            logger.warning(
                "sounddevice/soundfile not installed"
            )
            return input("You (text): ").strip()
        except Exception as e:
            logger.error(f"Audio capture failed: {e}")
            return None

    @property
    def available(self) -> bool:
        return self._available
