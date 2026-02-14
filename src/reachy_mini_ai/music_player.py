"""Music player — ytmusicapi + yt-dlp + ffmpeg + sounddevice."""

import enum
import json
import logging
import subprocess
import threading
import time
from collections import deque
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class PlayerState(enum.Enum):
    STOPPED = "stopped"
    PLAYING = "playing"
    PAUSED = "paused"


class TrackInfo:
    """Metadata for a queued/playing track."""

    def __init__(self, title: str, artist: str, video_id: str, duration: str = ""):
        self.title = title
        self.artist = artist
        self.video_id = video_id
        self.duration = duration

    def __repr__(self) -> str:
        return f"{self.artist} — {self.title}"


class MusicPlayer:
    """Plays music from YouTube Music via yt-dlp + ffmpeg → sounddevice.

    Pipeline: ytmusicapi.search() → yt-dlp (extract URL) → ffmpeg (decode PCM) → ring buffer → sd callback
    """

    def __init__(
        self,
        output_device: str = "",
        default_volume: float = 0.5,
        duck_volume: float = 0.15,
    ) -> None:
        self._output_device: str | int = output_device or ""
        self._volume = max(0.0, min(1.0, default_volume))
        self._duck_volume = duck_volume
        self._pre_duck_volume = self._volume

        self._state = PlayerState.STOPPED
        self._lock = threading.Lock()

        self._current_track: Optional[TrackInfo] = None
        self._queue: deque[TrackInfo] = deque()

        # Playback internals
        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stream = None  # sd.OutputStream
        self._ring: deque[np.ndarray] = deque()  # unbounded — reader throttles itself
        self._stop_event = threading.Event()
        self._ducking = False

        # Audio params (set when stream opens)
        self._sample_rate = 44100
        self._channels = 2

        # YTMusic client (lazy init)
        self._ytm = None

    # --- Public API ---

    def play_search(self, query: str) -> str:
        """Search YouTube Music and play the first result."""
        results = self._search(query)
        if not results:
            return f"Ничего не найдено по запросу '{query}'."

        track = results[0]
        self._stop_playback()
        self._start_playback(track)
        return f"Играю: {track}"

    def add_to_queue(self, query: str) -> str:
        """Search and add to queue."""
        results = self._search(query)
        if not results:
            return f"Ничего не найдено по запросу '{query}'."

        track = results[0]
        self._queue.append(track)

        if self._state == PlayerState.STOPPED:
            self._play_next()
            return f"Играю: {track}"
        return f"Добавлено в очередь: {track} (позиция {len(self._queue)})"

    def pause(self) -> str:
        with self._lock:
            if self._state != PlayerState.PLAYING:
                return "Ничего не играет."
            self._state = PlayerState.PAUSED
            if self._stream is not None:
                try:
                    self._stream.stop()
                except Exception:
                    pass
        return "Пауза."

    def resume(self) -> str:
        with self._lock:
            if self._state != PlayerState.PAUSED:
                return "Нечего продолжать."
            self._state = PlayerState.PLAYING
            if self._stream is not None:
                try:
                    self._stream.start()
                except Exception:
                    pass
        return "Продолжаю воспроизведение."

    def stop(self) -> str:
        self._stop_playback()
        self._queue.clear()
        return "Воспроизведение остановлено."

    def skip(self) -> str:
        self._stop_playback()
        if self._queue:
            self._play_next()
            return f"Следующий трек: {self._current_track}"
        return "Очередь пуста, воспроизведение остановлено."

    @property
    def volume(self) -> float:
        return self._volume

    @volume.setter
    def volume(self, val: float) -> None:
        self._volume = max(0.0, min(1.0, val))

    def set_volume(self, percent: float) -> str:
        self.volume = percent / 100.0
        return f"Громкость: {int(self.volume * 100)}%"

    def duck(self, enable: bool) -> None:
        """Lower volume when robot is speaking."""
        if enable and not self._ducking:
            self._ducking = True
            self._pre_duck_volume = self._volume
            self._volume = self._duck_volume
            logger.info(f"🔉 Music ducked to {self._duck_volume:.0%}")
        elif not enable and self._ducking:
            self._ducking = False
            self._volume = self._pre_duck_volume
            logger.info(f"🔊 Music unducked to {self._volume:.0%}")

    def get_now_playing(self) -> str:
        if self._state == PlayerState.STOPPED or not self._current_track:
            return "Ничего не играет."
        device_name = self._get_device_name()
        state_str = "на паузе" if self._state == PlayerState.PAUSED else "играет"
        return (
            f"{self._current_track} — {state_str}\n"
            f"Громкость: {int(self._volume * 100)}%\n"
            f"Устройство: {device_name}\n"
            f"В очереди: {len(self._queue)} треков"
        )

    def set_device(self, device: str) -> str:
        """Change output device. Restarts playback if currently playing."""
        import sounddevice as sd

        # Find matching device
        devices = sd.query_devices()
        found = None
        for i, d in enumerate(devices):
            if d["max_output_channels"] > 0 and device.lower() in d["name"].lower():
                found = (i, d["name"])
                break

        if found is None:
            return f"Устройство '{device}' не найдено. Используй list_audio_devices."

        was_playing = self._state == PlayerState.PLAYING
        track = self._current_track

        if was_playing:
            self._stop_playback()

        self._output_device = found[0]
        logger.info(f"🔊 Music device changed to: {found[1]}")

        if was_playing and track:
            self._start_playback(track)
            return f"Переключено на: {found[1]}, воспроизведение продолжается."
        return f"Устройство: {found[1]}"

    @staticmethod
    def list_output_devices() -> str:
        import sounddevice as sd

        devices = sd.query_devices()
        lines = []
        for i, d in enumerate(devices):
            if d["max_output_channels"] > 0:
                default = " (по умолчанию)" if i == sd.default.device[1] else ""
                lines.append(f"- [{i}] {d['name']}{default}")
        return "Доступные устройства вывода:\n" + "\n".join(lines) if lines else "Нет устройств."

    @property
    def state(self) -> PlayerState:
        return self._state

    # --- Internal ---

    def _search(self, query: str, limit: int = 3) -> list[TrackInfo]:
        """Search YouTube Music and return TrackInfo list."""
        try:
            if self._ytm is None:
                from ytmusicapi import YTMusic
                self._ytm = YTMusic()

            results = self._ytm.search(query, filter="songs", limit=limit)
            tracks = []
            for r in results:
                if r.get("resultType") != "song":
                    continue
                artists = ", ".join(a["name"] for a in r.get("artists", []))
                track = TrackInfo(
                    title=r.get("title", "Unknown"),
                    artist=artists or "Unknown",
                    video_id=r.get("videoId", ""),
                    duration=r.get("duration", ""),
                )
                tracks.append(track)
            return tracks
        except Exception as e:
            logger.error(f"YTMusic search error: {e}")
            return []

    def _start_playback(self, track: TrackInfo) -> None:
        """Start playing a track."""
        import sounddevice as sd

        self._stop_event.clear()
        self._ring.clear()
        self._current_track = track

        # Extract audio URL via yt-dlp
        url = f"https://music.youtube.com/watch?v={track.video_id}"
        try:
            result = subprocess.run(
                ["yt-dlp", "--print", "urls", "-f", "bestaudio", "--no-warnings", url],
                capture_output=True, text=True, timeout=15,
            )
            stream_url = result.stdout.strip().split("\n")[0]
            if not stream_url:
                logger.error(f"yt-dlp returned no URL for {track}")
                return
        except Exception as e:
            logger.error(f"yt-dlp error: {e}")
            return

        # Determine output device params
        device_info = None
        device_arg = self._output_device if self._output_device != "" else None
        try:
            if device_arg is not None:
                device_info = sd.query_devices(device_arg)
            else:
                device_info = sd.query_devices(sd.default.device[1])
        except Exception:
            device_info = sd.query_devices(sd.default.device[1])

        self._sample_rate = int(device_info.get("default_samplerate", 44100))
        self._channels = min(2, device_info.get("max_output_channels", 2))

        # Start ffmpeg to decode audio stream to raw PCM
        ffmpeg_cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", stream_url,
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", str(self._channels),
            "-ar", str(self._sample_rate),
            "-",
        ]
        try:
            self._ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
        except Exception as e:
            logger.error(f"ffmpeg start error: {e}")
            return

        # Open sounddevice output stream
        try:
            self._stream = sd.OutputStream(
                samplerate=self._sample_rate,
                channels=self._channels,
                device=device_arg,
                dtype="float32",
                callback=self._sd_callback,
                blocksize=1024,
            )
            self._stream.start()
        except Exception as e:
            logger.error(f"sounddevice OutputStream error: {e}")
            self._cleanup_ffmpeg()
            return

        # Start reader thread
        self._reader_thread = threading.Thread(
            target=self._read_ffmpeg, daemon=True, name="music-reader",
        )
        self._reader_thread.start()

        self._state = PlayerState.PLAYING
        logger.info(f"🎵 Playing: {track} on {device_info['name']}")

    def _read_ffmpeg(self) -> None:
        """Read PCM data from ffmpeg stdout and push to ring buffer."""
        chunk_samples = 1024
        bytes_per_sample = 4 * self._channels  # float32
        chunk_bytes = chunk_samples * bytes_per_sample
        max_buffer = 500  # ~11s at 44.1kHz — throttle when buffer too far ahead

        try:
            while not self._stop_event.is_set() and self._ffmpeg_proc:
                # Throttle: wait if buffer is too far ahead of playback
                while len(self._ring) > max_buffer and not self._stop_event.is_set():
                    time.sleep(0.05)

                data = self._ffmpeg_proc.stdout.read(chunk_bytes)
                if not data:
                    break
                arr = np.frombuffer(data, dtype=np.float32).reshape(-1, self._channels)
                self._ring.append(arr)
        except Exception as e:
            if not self._stop_event.is_set():
                logger.error(f"Music reader error: {e}")
        finally:
            if not self._stop_event.is_set():
                # Wait for ring buffer to drain before declaring track finished
                while self._ring and not self._stop_event.is_set():
                    time.sleep(0.1)
                logger.info("🎵 Track finished")
                self._cleanup_ffmpeg()
                if self._queue:
                    self._play_next()
                else:
                    self._state = PlayerState.STOPPED

    def _sd_callback(self, outdata, frames, time_info, status):
        """sounddevice callback — pull from ring buffer, apply volume."""
        if self._ring:
            chunk = self._ring.popleft()
            if len(chunk) < frames:
                outdata[:len(chunk)] = chunk * self._volume
                outdata[len(chunk):] = 0
            else:
                outdata[:] = chunk[:frames] * self._volume
        else:
            outdata[:] = 0

    def _stop_playback(self) -> None:
        """Stop current playback."""
        self._stop_event.set()

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        self._cleanup_ffmpeg()

        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2)
            self._reader_thread = None

        self._ring.clear()
        self._current_track = None
        self._state = PlayerState.STOPPED

    def _cleanup_ffmpeg(self) -> None:
        if self._ffmpeg_proc is not None:
            try:
                self._ffmpeg_proc.kill()
                self._ffmpeg_proc.wait(timeout=2)
            except Exception:
                pass
            self._ffmpeg_proc = None

    def _play_next(self) -> None:
        """Pop from queue and start playback."""
        if self._queue:
            track = self._queue.popleft()
            self._start_playback(track)

    def _get_device_name(self) -> str:
        try:
            import sounddevice as sd
            if self._output_device != "":
                info = sd.query_devices(self._output_device)
            else:
                info = sd.query_devices(sd.default.device[1])
            return info["name"]
        except Exception:
            return "неизвестно"

    def shutdown(self) -> None:
        """Clean shutdown."""
        self._stop_playback()
        self._queue.clear()
