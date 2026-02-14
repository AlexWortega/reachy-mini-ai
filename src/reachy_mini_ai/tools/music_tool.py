"""LLM-callable music tools — play, pause, skip, volume, device management."""

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..music_player import MusicPlayer

logger = logging.getLogger(__name__)


class MusicTools:
    """LLM tools for controlling the music player."""

    def __init__(self, player: "MusicPlayer") -> None:
        self._player = player

    def play_music(self, query: str) -> str:
        logger.info(f"🎵 play_music: '{query}'")
        return self._player.play_search(query)

    def pause_music(self) -> str:
        return self._player.pause()

    def resume_music(self) -> str:
        return self._player.resume()

    def stop_music(self) -> str:
        return self._player.stop()

    def skip_track(self) -> str:
        return self._player.skip()

    def add_to_queue(self, query: str) -> str:
        return self._player.add_to_queue(query)

    def set_music_volume(self, percent: float) -> str:
        return self._player.set_volume(percent)

    def now_playing(self) -> str:
        return self._player.get_now_playing()

    def list_audio_devices(self) -> str:
        return self._player.list_output_devices()

    def set_music_device(self, device: str) -> str:
        return self._player.set_device(device)

    def get_tool_declarations(self) -> list[dict]:
        return [
            {
                "name": "play_music",
                "description": "Найти и включить музыку по запросу (название, исполнитель, жанр, настроение).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Поисковый запрос (напр. 'весёлая музыка', 'Queen Bohemian Rhapsody').",
                        },
                    },
                    "required": ["query"],
                },
                "handler": self.play_music,
            },
            {
                "name": "pause_music",
                "description": "Поставить музыку на паузу.",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.pause_music,
            },
            {
                "name": "resume_music",
                "description": "Продолжить воспроизведение музыки после паузы.",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.resume_music,
            },
            {
                "name": "stop_music",
                "description": "Остановить музыку и очистить очередь.",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.stop_music,
            },
            {
                "name": "skip_track",
                "description": "Пропустить текущий трек и перейти к следующему в очереди.",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.skip_track,
            },
            {
                "name": "add_to_queue",
                "description": "Добавить трек в очередь воспроизведения.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Поисковый запрос для трека.",
                        },
                    },
                    "required": ["query"],
                },
                "handler": self.add_to_queue,
            },
            {
                "name": "set_music_volume",
                "description": "Установить громкость музыки (0-100).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "percent": {
                            "type": "number",
                            "description": "Громкость в процентах (0-100).",
                        },
                    },
                    "required": ["percent"],
                },
                "handler": self.set_music_volume,
            },
            {
                "name": "now_playing",
                "description": "Показать что сейчас играет, на какой колонке, громкость и очередь.",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.now_playing,
            },
            {
                "name": "list_audio_devices",
                "description": "Показать список доступных аудио-устройств (колонки, наушники).",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.list_audio_devices,
            },
            {
                "name": "set_music_device",
                "description": "Переключить воспроизведение музыки на другое устройство (колонку).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "device": {
                            "type": "string",
                            "description": "Название устройства (или часть названия).",
                        },
                    },
                    "required": ["device"],
                },
                "handler": self.set_music_device,
            },
        ]
