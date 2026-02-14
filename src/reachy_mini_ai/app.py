"""Main Reachy Mini AI Assistant application."""

import enum
import logging
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from typing import Optional

import numpy as np
import scipy.signal

from reachy_mini.apps.app import ReachyMiniApp
from reachy_mini.reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from .audio_chat import AudioChat, StreamingAudioResponse
from .background_jobs import BackgroundJobManager
from .config import Config
from .expressions import ExpressionManager
from .face_recognition_mod import DetectedFace
from .interruption import InterruptionDetector
from .llm_brain import LLMBrain
from .memory import MemoryStore
from .person_manager import PersonInfo, PersonManager
from .skills.manager import SkillManager
from .emotion_engine import EmotionEngine
from .music_player import MusicPlayer
from .tools.deep_research import DeepResearchTool
from .tools.memory_tools import MemoryTools
from .tools.music_tool import MusicTools
from .tools.robot_control import RobotControlTool
from .voice_recognition_mod import SpeakerMatch
from .wake_word import WakeWordDetector

logger = logging.getLogger(__name__)


class AppState(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    GREETING_NEW_PERSON = "greeting_new_person"


class ReachyMiniAIAssistant(ReachyMiniApp):
    """AI Assistant app for Reachy Mini with face/voice recognition and tool use."""

    request_media_backend: str | None = "default"

    def __init__(self, config: Optional[Config] = None) -> None:
        super().__init__()
        self._config = config or Config()

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Main application loop."""
        config = self._config
        missing = config.validate()
        if missing:
            raise RuntimeError(f"Missing configuration: {', '.join(missing)}")

        # --- Initialize subsystems ---
        memory = MemoryStore(config)
        memory.start()

        person_mgr = PersonManager(config)
        person_mgr.start()

        expression_mgr = ExpressionManager()
        expression_mgr.start()

        job_manager = BackgroundJobManager(config)
        audio_chat = AudioChat(config)
        llm_brain = LLMBrain(config)
        interruption = InterruptionDetector(config)

        # --- Register tools (research + memory + music) ---
        research_tool = DeepResearchTool(config, job_manager)
        robot_tool = RobotControlTool(expression_mgr)
        memory_tools = MemoryTools(memory)
        music_player = MusicPlayer()
        self._music_player = music_player
        music_tools = MusicTools(music_player)

        for tool_provider in [research_tool, memory_tools, music_tools]:
            for decl in tool_provider.get_tool_declarations():
                llm_brain.register_tool(
                    name=decl["name"],
                    description=decl["description"],
                    parameters=decl["parameters"],
                    handler=decl["handler"],
                )

        # --- Background emotion engine (small model picks emotions) ---
        emotion_engine = EmotionEngine(config, robot_tool, expression_mgr)

        # --- Autonomous brain executor (parallel, non-blocking) ---
        brain_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="brain")

        # --- Load and register skills ---
        skill_manager = SkillManager(config.skills_config_path)
        skill_manager.load_skills()
        skill_manager.register_all(llm_brain)

        # --- Wake word detector ---
        state = AppState.IDLE
        state_lock = threading.Lock()

        def on_wake_word(keyword: str) -> None:
            nonlocal state
            with state_lock:
                if state == AppState.IDLE:
                    logger.info(f"Wake word '{keyword}' detected!")
                    state = AppState.LISTENING

        wake_detector = WakeWordDetector(config, on_wake_word)
        wake_detector.start()

        # --- Start media ---
        has_media = hasattr(reachy_mini.media, 'start_recording') and callable(getattr(reachy_mini.media, 'start_recording', None))
        try:
            reachy_mini.media.start_recording()
            reachy_mini.media.start_playing()
        except Exception as e:
            logger.warning(f"Media start failed (headless?): {e}")
            has_media = False
        reachy_mini.wake_up()

        # --- Determine actual audio sample rate ---
        device_sample_rate = config.sample_rate  # default 16000
        if has_media:
            try:
                device_sample_rate = reachy_mini.media.get_input_audio_samplerate()
                logger.info(f"🎙️ Device input sample rate: {device_sample_rate} Hz (Vosk expects {config.sample_rate} Hz)")
            except Exception:
                pass
        wake_detector.device_sample_rate = device_sample_rate

        # --- Try local camera fallback (e.g. MacBook camera) ---
        local_camera = None
        if not has_media or reachy_mini.media.camera is None:
            try:
                import cv2
                cam = cv2.VideoCapture(0)
                if cam.isOpened():
                    local_camera = cam
                    logger.info("Using local camera (device 0) for face recognition.")
                else:
                    cam.release()
                    logger.info("No local camera available.")
            except Exception as e:
                logger.info(f"Local camera not available: {e}")

        # --- State variables ---
        audio_chunks: list[np.ndarray] = []
        recording_start_time = 0.0
        silence_duration = 0.0
        last_face_check = 0.0
        last_idle_move = 0.0
        visible_faces: list[DetectedFace] = []
        last_speaker_match: Optional[SpeakerMatch] = None
        greeting_step = 0  # 0=ask name, 1=confirm
        last_interrupted_transcript = ""  # what robot was saying when interrupted

        try:
            while not stop_event.is_set():
                loop_start = time.time()

                # --- Audio input ---
                audio_sample = None
                if has_media:
                    try:
                        audio_sample = reachy_mini.media.get_audio_sample()
                    except Exception:
                        pass
                # Debug: log audio status periodically
                now = time.time()
                if int(now) % 5 == 0 and int(now) != getattr(self, '_last_audio_log', 0):
                    self._last_audio_log = int(now)
                    if audio_sample is not None:
                        mono = audio_sample[:, 0] if audio_sample.ndim == 2 else audio_sample
                        rms = float(np.sqrt(np.mean(mono**2)))
                        logger.info(f"🎙️ Audio: shape={audio_sample.shape}, rms={rms:.4f}, has_media={has_media}")
                    else:
                        logger.info(f"🎙️ Audio: None (has_media={has_media})")

                # --- Face recognition (throttled) ---
                if now - last_face_check > config.face_recognition_interval:
                    frame = None
                    if has_media:
                        try:
                            frame = reachy_mini.media.get_frame()
                        except Exception:
                            pass
                    if frame is None and local_camera is not None:
                        ret, frame = local_camera.read()
                        if not ret:
                            frame = None
                    if frame is not None:
                        visible_faces = person_mgr.face_system.process_frame(
                            frame, force=True
                        )
                        if visible_faces:
                            for vf in visible_faces:
                                if vf.person_id:
                                    logger.info(f"👁️ Face detected: person_id={vf.person_id} (confidence={vf.confidence:.2f})")
                                else:
                                    logger.info(f"👁️ Unknown face detected (confidence={vf.confidence:.2f})")
                    last_face_check = now

                # --- Process robot action queue ---
                self._process_actions(reachy_mini, robot_tool, expression_mgr)

                # --- State machine ---
                with state_lock:
                    current_state = state

                if current_state == AppState.IDLE:
                    if audio_sample is not None:
                        detected = wake_detector.feed_audio(audio_sample)
                        if detected:
                            logger.info("🎤 Wake word detected! Switching to LISTENING...")
                    # Idle behavior
                    if now - last_idle_move > 6.0:
                        expression_mgr.idle_look(reachy_mini)
                        last_idle_move = now
                    # Check state again (wake word callback may have changed it)
                    with state_lock:
                        if state == AppState.LISTENING:
                            logger.info("🎧 LISTENING — recording audio...")
                            audio_chunks.clear()
                            recording_start_time = time.time()
                            silence_duration = 0.0

                elif current_state == AppState.LISTENING:
                    if audio_sample is not None:
                        audio_chunks.append(audio_sample)
                        mono = audio_sample[:, 0] if audio_sample.ndim == 2 else audio_sample
                        rms = float(np.sqrt(np.mean(mono**2)))
                        if rms < config.vad_energy_threshold:
                            silence_duration += len(mono) / device_sample_rate
                        else:
                            silence_duration = 0.0

                        elapsed_recording = time.time() - recording_start_time
                        if silence_duration > config.silence_timeout:
                            logger.info(f"🔇 Silence detected ({silence_duration:.1f}s). Recorded {elapsed_recording:.1f}s total.")
                            with state_lock:
                                state = AppState.PROCESSING
                        elif elapsed_recording > config.max_recording_duration:
                            logger.info(f"⏱️ Max recording duration reached ({elapsed_recording:.1f}s).")
                            with state_lock:
                                state = AppState.PROCESSING

                elif current_state == AppState.PROCESSING:
                    was_interrupted, interrupted_text = self._handle_processing(
                        reachy_mini, config, audio_chunks, audio_chat,
                        llm_brain, memory, person_mgr, visible_faces,
                        interruption, job_manager, state_lock,
                        emotion_engine, brain_executor,
                        last_interrupted_transcript,
                    )
                    audio_chunks.clear()
                    silence_duration = 0.0

                    if was_interrupted:
                        last_interrupted_transcript = interrupted_text
                        # Go straight to LISTENING (no wake word needed)
                        with state_lock:
                            state = AppState.LISTENING
                            current_state = state
                        logger.info("🎧 LISTENING — recording after interruption...")
                        recording_start_time = time.time()
                    else:
                        last_interrupted_transcript = ""
                        # Normal finish → back to IDLE
                        with state_lock:
                            state = AppState.IDLE
                            current_state = state

                elif current_state == AppState.GREETING_NEW_PERSON:
                    self._handle_greeting(
                        reachy_mini, config, audio_chat, person_mgr,
                        memory, visible_faces, greeting_step, state_lock,
                    )
                    # Return to IDLE after greeting attempt
                    with state_lock:
                        state = AppState.IDLE
                        current_state = state
                    person_mgr.is_pending_new_person = False

                # Loop pacing
                elapsed = time.time() - loop_start
                if elapsed < 0.05:
                    time.sleep(0.05 - elapsed)

        finally:
            wake_detector.stop()
            if local_camera is not None:
                local_camera.release()
            if has_media:
                try:
                    reachy_mini.media.stop_recording()
                    reachy_mini.media.stop_playing()
                except Exception:
                    pass
            music_player.shutdown()
            emotion_engine.shutdown()
            brain_executor.shutdown(wait=False)
            job_manager.shutdown()
            skill_manager.teardown_all()
            memory.stop()
            person_mgr.stop()
            reachy_mini.goto_sleep()

    def _handle_processing(
        self,
        mini: ReachyMini,
        config: Config,
        audio_chunks: list[np.ndarray],
        audio_chat: AudioChat,
        llm_brain: LLMBrain,
        memory: MemoryStore,
        person_mgr: PersonManager,
        visible_faces: list[DetectedFace],
        interruption: InterruptionDetector,
        job_manager: BackgroundJobManager,
        state_lock: threading.Lock,
        emotion_engine: Optional["EmotionEngine"] = None,
        brain_executor: Optional[ThreadPoolExecutor] = None,
        prev_interrupted_transcript: str = "",
    ) -> tuple[bool, str]:
        """Process recorded audio. Returns (was_interrupted, interrupted_transcript)."""
        if not audio_chunks:
            logger.info("⚡ PROCESSING — no audio chunks, returning to IDLE.")
            return False, ""

        full_audio = np.concatenate(audio_chunks, axis=0)
        duration = len(full_audio) / config.sample_rate
        logger.info(f"⚡ PROCESSING — {duration:.1f}s of audio ({len(audio_chunks)} chunks)")

        # Voice recognition
        logger.info("🔊 Running voice recognition...")
        speaker_match = person_mgr.voice_system.process_audio(
            full_audio, config.sample_rate
        )
        if speaker_match and speaker_match.person_id:
            logger.info(f"🔊 Speaker identified: person_id={speaker_match.person_id} (confidence={speaker_match.confidence:.2f})")
        elif speaker_match:
            logger.info(f"🔊 Unknown speaker (best confidence={speaker_match.confidence:.2f})")
        else:
            logger.info("🔊 No voice match (too short or encoder unavailable)")

        # Person identification
        person_info = person_mgr.identify(visible_faces, speaker_match, memory)
        if person_info:
            logger.info(f"👤 Person: {person_info.name} (source={person_info.source}, confidence={person_info.confidence:.2f})")
        else:
            logger.info("👤 No person identified")

        # Build context (including interrupted transcript if any)
        context = self._build_context(person_info, person_mgr, job_manager, prev_interrupted_transcript)

        # Duck music while robot speaks
        if hasattr(self, '_music_player') and self._music_player:
            self._music_player.duck(True)

        # Send to GPT-4o audio — STREAMING (play as chunks arrive)
        logger.info(f"🤖 Streaming audio from GPT via OpenRouter...")
        streaming = audio_chat.send_audio_streaming(
            audio_data=full_audio,
            sample_rate=mini.media.get_input_audio_samplerate(),
            system_message=config.system_prompt,
            context_text=context,
        )

        # Play audio chunks as they arrive from GPT (streaming playback)
        was_interrupted = self._play_streaming_interruptible(
            mini, streaming, interruption, state_lock,
        )

        # Wait for stream to finish (transcript may still be arriving)
        streaming.wait_done(timeout=5.0)

        if streaming.error:
            logger.warning(f"❌ Audio stream error: {streaming.error}")
            return False, ""

        transcript = streaming.transcript
        if transcript:
            logger.info(f"💬 Transcript: \"{transcript[:100]}{'...' if len(transcript) > 100 else ''}\"")

        # Fire emotion engine + LLM tool calling in background (non-blocking)
        if emotion_engine and transcript:
            emotion_engine.process_turn(user_text=transcript, assistant_text=transcript)

        if brain_executor and transcript:
            brain_executor.submit(
                self._autonomous_brain_task,
                llm_brain, config, transcript, context,
            )

        # Unduck music after speaking
        if hasattr(self, '_music_player') and self._music_player:
            self._music_player.duck(False)

        if was_interrupted:
            logger.info("🔄 Interrupted — switching to LISTENING for user input.")
            if emotion_engine:
                emotion_engine.record_interruption()
        else:
            logger.info("✅ Done speaking, returning to IDLE.")
        return was_interrupted, transcript if was_interrupted else ""

    @staticmethod
    def _autonomous_brain_task(
        llm_brain: LLMBrain,
        config: Config,
        transcript: str,
        context: str,
    ) -> None:
        """Background task: LLM autonomously decides what tools to call."""
        try:
            logger.info(f"🧠 [brain] Processing: \"{transcript[:60]}...\"")
            llm_response = llm_brain.chat(user_message=transcript, context=context)
            if llm_response:
                logger.info(f"🧠 [brain] Done: \"{llm_response[:80]}...\"")
            else:
                logger.info("🧠 [brain] No action needed.")
        except Exception as e:
            logger.error(f"❌ [brain] Error: {e}")

    def _play_streaming_interruptible(
        self,
        mini: ReachyMini,
        streaming: StreamingAudioResponse,
        interruption: InterruptionDetector,
        state_lock: threading.Lock,
    ) -> bool:
        """Play audio chunks as they arrive from GPT stream. Returns True if interrupted."""
        import queue as queue_mod

        output_rate = mini.media.get_output_audio_samplerate()
        source_rate = streaming.sample_rate  # 24000
        interrupted = False
        chunks_played = 0
        first_chunk_time = None

        interruption.start_monitoring()

        while True:
            try:
                chunk_24k = streaming.audio_queue.get(timeout=10.0)
            except queue_mod.Empty:
                logger.warning("🔈 Streaming timeout — no audio chunk in 10s")
                break

            if chunk_24k is None:
                # End of stream
                break

            if first_chunk_time is None:
                first_chunk_time = time.time()
                logger.info("🔈 SPEAKING — first audio chunk arrived, playing...")

            # Resample from 24kHz to output rate
            if source_rate != output_rate and len(chunk_24k) > 0:
                new_len = int(len(chunk_24k) * output_rate / source_rate)
                if new_len > 0:
                    chunk_out = scipy.signal.resample(chunk_24k, new_len).astype(np.float32)
                else:
                    continue
            else:
                chunk_out = chunk_24k

            # Push to speaker
            mini.media.push_audio_sample(chunk_out)
            chunks_played += 1
            time.sleep(len(chunk_out) / output_rate * 0.9)

            # Check interruption after first 1s
            if chunks_played > 10:
                mic_sample = None
                try:
                    mic_sample = mini.media.get_audio_sample()
                except Exception:
                    pass
                if mic_sample is not None:
                    interruption.feed_audio(mic_sample)
                if interruption.is_interrupted:
                    interrupted = True
                    break

        interruption.stop_monitoring()
        logger.info(f"🔈 Streamed {chunks_played} chunks{' (interrupted!)' if interrupted else ''}")

        if interrupted:
            logger.info("🛑 Speech interrupted by user!")
            try:
                mini.media.clear_output_buffer()
            except Exception:
                pass
            interruption.reset()

        return interrupted

    def _play_audio_interruptible(
        self,
        mini: ReachyMini,
        audio_data: np.ndarray,
        source_rate: int,
        interruption: InterruptionDetector,
        state_lock: threading.Lock,
    ) -> bool:
        """Play audio in small chunks, checking for interruption.

        Returns True if speech was interrupted by user.
        """
        output_rate = mini.media.get_output_audio_samplerate()

        if source_rate != output_rate:
            new_length = int(len(audio_data) * output_rate / source_rate)
            play_audio = scipy.signal.resample(audio_data, new_length).astype(
                np.float32
            )
        else:
            play_audio = audio_data.astype(np.float32)

        chunk_size = output_rate // 10  # 100ms chunks
        total_chunks = (len(play_audio) + chunk_size - 1) // chunk_size
        duration = len(play_audio) / output_rate
        logger.info(f"🔈 Playing {duration:.1f}s ({total_chunks} chunks)")

        interruption.start_monitoring()
        chunks_played = 0
        interrupted = False

        for i in range(0, len(play_audio), chunk_size):
            # Check interruption after first 1s (skip initial speaker bleed)
            if chunks_played > 10:
                mic_sample = None
                try:
                    mic_sample = mini.media.get_audio_sample()
                except Exception:
                    pass
                if mic_sample is not None:
                    interruption.feed_audio(mic_sample)
                if interruption.is_interrupted:
                    interrupted = True
                    break

            chunk = play_audio[i : i + chunk_size]
            mini.media.push_audio_sample(chunk)
            chunks_played += 1
            time.sleep(len(chunk) / output_rate * 0.9)

        interruption.stop_monitoring()
        logger.info(f"🔈 Played {chunks_played}/{total_chunks} chunks{' (interrupted!)' if interrupted else ''}")

        if interrupted:
            logger.info("🛑 Speech interrupted by user!")
            try:
                mini.media.clear_output_buffer()
            except Exception:
                pass
            interruption.reset()

        return interrupted

    def _handle_greeting(
        self,
        mini: ReachyMini,
        config: Config,
        audio_chat: AudioChat,
        person_mgr: PersonManager,
        memory: MemoryStore,
        visible_faces: list[DetectedFace],
        greeting_step: int,
        state_lock: threading.Lock,
    ) -> None:
        """Handle the new-person greeting flow."""
        if greeting_step == 0:
            # Ask for name using GPT-4o (generate TTS)
            # For simplicity, use a text prompt to GPT-4o
            prompt_audio = self._text_to_prompt_audio(
                audio_chat,
                "Привет! Я тебя не узнаю. Как тебя зовут?",
                config,
            )
            if prompt_audio is not None:
                self._play_audio_interruptible(
                    mini, prompt_audio.audio_data, prompt_audio.sample_rate,
                    InterruptionDetector(config), state_lock,
                )

            # Now listen for response
            with state_lock:
                # Transition handled by main loop going back to LISTENING
                # The next processing cycle will extract the name
                pass

        # For now, transition back to IDLE (full flow requires multi-turn state)
        with state_lock:
            pass

    def _text_to_prompt_audio(self, audio_chat, text, config):
        """Use GPT-4o to generate speech from text (as a workaround for TTS)."""
        # Create a minimal audio input (silence) and use system message to force output
        silence = np.zeros(config.sample_rate, dtype=np.float32)  # 1s silence
        return audio_chat.send_audio(
            audio_data=silence,
            sample_rate=config.sample_rate,
            system_message=f"Скажи следующее дословно: {text}",
        )

    def _process_actions(
        self,
        mini: ReachyMini,
        robot_tool: RobotControlTool,
        expression_mgr: ExpressionManager,
    ) -> None:
        try:
            action = robot_tool.action_queue.get_nowait()
        except Empty:
            return

        action_type = action.get("type")
        try:
            if action_type == "goto":
                pose = create_head_pose(
                    yaw=action.get("yaw", 0),
                    pitch=action.get("pitch", 0),
                    roll=action.get("roll", 0),
                    degrees=True,
                )
                mini.goto_target(head=pose, duration=action.get("duration", 1.0))
            elif action_type == "emotion":
                expression_mgr.play_emotion(mini, action["emotion"])
            elif action_type == "nod":
                expression_mgr.nod(mini)
            elif action_type == "shake":
                expression_mgr.shake_head(mini)
            elif action_type == "antenna_wiggle":
                expression_mgr.wiggle_antennas(mini)
            else:
                logger.warning(f"Unknown action type: {action_type}")
        except Exception as e:
            logger.error(f"Action execution error: {e}")

    def _build_context(
        self,
        person_info: Optional[PersonInfo],
        person_mgr: PersonManager,
        job_manager: BackgroundJobManager,
        interrupted_transcript: str = "",
    ) -> str:
        parts = []

        if interrupted_transcript:
            parts.append(
                f"Тебя только что перебили. Ты говорила: \"{interrupted_transcript}\" "
                "Не продолжай старую речь. Начни заново, учитывая что пользователь хочет сказать что-то новое."
            )

        if person_info:
            parts.append(
                f"Текущий собеседник: {person_info.name} "
                f"(уверенность: {person_info.confidence:.0%}, "
                f"источник: {person_info.source})"
            )
            if person_info.facts:
                facts_str = "; ".join(person_info.facts[:5])
                parts.append(f"Известно о {person_info.name}: {facts_str}")
        elif person_mgr.is_pending_new_person:
            parts.append("Обнаружен новый незнакомый человек.")

        completed = job_manager.get_completed_results()
        if completed:
            for job in completed:
                parts.append(f"Фоновое исследование завершено ({job.name}): {job.result}")
            job_manager.cleanup_completed()

        return "\n".join(parts) if parts else ""


def main() -> None:
    """Entry point for the AI assistant."""
    logging.basicConfig(level=logging.INFO)
    app = ReachyMiniAIAssistant()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()


if __name__ == "__main__":
    main()
