"""GPT-4o audio-preview based audio chat via REST API (streaming)."""

import base64
import io
import logging
import queue
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
import numpy.typing as npt
import soundfile as sf

from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class AudioResponse:
    """Response from the audio chat API."""

    audio_data: npt.NDArray[np.float32]
    sample_rate: int
    transcript: str


class StreamingAudioResponse:
    """Streaming response — audio chunks arrive via queue, transcript available after stream ends."""

    def __init__(self) -> None:
        self.audio_queue: queue.Queue[Optional[npt.NDArray[np.float32]]] = queue.Queue()
        self.transcript = ""
        self.sample_rate = 24000
        self.error: Optional[str] = None
        self._done = threading.Event()

    def is_done(self) -> bool:
        return self._done.is_set()

    def wait_done(self, timeout: float = 30.0) -> None:
        self._done.wait(timeout)


class AudioChat:
    """Send audio to GPT-4o-audio-preview, get audio + text back (streaming)."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = None
        self._conversation_history: list[dict] = []

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI

            kwargs = {"api_key": self._config.effective_api_key}
            if self._config.effective_base_url:
                kwargs["base_url"] = self._config.effective_base_url
            self._client = OpenAI(**kwargs)

    def reset_conversation(self) -> None:
        self._conversation_history.clear()

    def send_audio_streaming(
        self,
        audio_data: npt.NDArray[np.float32],
        sample_rate: int,
        system_message: str = "",
        context_text: str = "",
    ) -> StreamingAudioResponse:
        """Send audio and return a StreamingAudioResponse.

        Audio chunks are pushed to response.audio_queue as they arrive.
        None sentinel signals end of stream.
        Transcript available after stream ends.
        """
        response = StreamingAudioResponse()

        def _stream_worker():
            try:
                self._ensure_client()

                # Convert to mono WAV bytes
                if audio_data.ndim == 2:
                    mono = np.mean(audio_data, axis=1).astype(np.float32)
                else:
                    mono = audio_data

                wav_buffer = io.BytesIO()
                sf.write(wav_buffer, mono, sample_rate, format="WAV", subtype="PCM_16")
                wav_bytes = wav_buffer.getvalue()
                audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")

                messages: list[dict] = []
                if system_message:
                    messages.append({"role": "system", "content": system_message})
                if context_text:
                    messages.append({"role": "system", "content": f"Контекст: {context_text}"})
                messages.extend(self._conversation_history)
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                        ],
                    }
                )

                stream = self._client.chat.completions.create(
                    model=self._config.audio_model,
                    modalities=["text", "audio"],
                    audio={"voice": "alloy", "format": "pcm16"},
                    messages=messages,
                    stream=True,
                )

                transcript_parts: list[str] = []
                text_parts: list[str] = []
                pcm_buffer = bytearray()
                # Push audio in ~100ms chunks at 24kHz (4800 samples * 2 bytes = 9600 bytes)
                push_threshold = 9600

                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta

                    audio_delta = getattr(delta, 'audio', None)
                    if audio_delta is not None:
                        if isinstance(audio_delta, dict):
                            if audio_delta.get('data'):
                                pcm_buffer.extend(base64.b64decode(audio_delta['data']))
                            if audio_delta.get('transcript'):
                                transcript_parts.append(audio_delta['transcript'])
                        else:
                            if getattr(audio_delta, 'data', None):
                                pcm_buffer.extend(base64.b64decode(audio_delta.data))
                            if getattr(audio_delta, 'transcript', None):
                                transcript_parts.append(audio_delta.transcript)

                        # Push accumulated audio when we have enough
                        while len(pcm_buffer) >= push_threshold:
                            chunk_bytes = bytes(pcm_buffer[:push_threshold])
                            pcm_buffer = pcm_buffer[push_threshold:]
                            audio_np = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                            response.audio_queue.put(audio_np)

                    if delta.content:
                        text_parts.append(delta.content)

                # Push remaining audio
                if pcm_buffer:
                    audio_np = np.frombuffer(bytes(pcm_buffer), dtype=np.int16).astype(np.float32) / 32768.0
                    response.audio_queue.put(audio_np)

                response.transcript = "".join(transcript_parts) or "".join(text_parts)

                # Update conversation history
                self._conversation_history.append(
                    {"role": "user", "content": "[аудио ввод пользователя]"}
                )
                self._conversation_history.append(
                    {"role": "assistant", "content": response.transcript}
                )
                if len(self._conversation_history) > 20:
                    self._conversation_history = self._conversation_history[-20:]

            except Exception as e:
                logger.error(f"Audio chat streaming error: {e}")
                response.error = str(e)
            finally:
                response.audio_queue.put(None)  # sentinel
                response._done.set()

        thread = threading.Thread(target=_stream_worker, daemon=True)
        thread.start()
        return response

    def send_audio(
        self,
        audio_data: npt.NDArray[np.float32],
        sample_rate: int,
        system_message: str = "",
        context_text: str = "",
    ) -> Optional[AudioResponse]:
        """Non-streaming wrapper. Waits for full response."""
        streaming = self.send_audio_streaming(
            audio_data, sample_rate, system_message, context_text,
        )

        all_chunks: list[npt.NDArray[np.float32]] = []
        while True:
            chunk = streaming.audio_queue.get(timeout=30.0)
            if chunk is None:
                break
            all_chunks.append(chunk)

        if streaming.error:
            return None

        if all_chunks:
            full_audio = np.concatenate(all_chunks)
        else:
            return None

        return AudioResponse(
            audio_data=full_audio,
            sample_rate=streaming.sample_rate,
            transcript=streaming.transcript,
        )
