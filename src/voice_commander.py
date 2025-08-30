import whisper
import sounddevice as sd
import numpy as np
import threading
import time
import queue
from typing import Optional, List
import logging
import string
import re


class VoiceCommander:
    """
    Handles real-time voice command recognition using the Whisper model.

    This class runs in a separate thread to continuously listen for audio,
    transcribe it, and match it against a predefined list of commands.
    """

    # --- Configuration Constants ---
    MODEL_SIZE = "base"
    SAMPLE_RATE = 16000  # Whisper's required sample rate
    CHUNK_DURATION = 1.5  # Seconds of audio to process at a time

    def __init__(self, action_queue: queue.Queue, available_commands: List[str]):
        """
        Initializes the VoiceCommander.

        Args:
            action_queue: A thread-safe queue to put recognized commands into.
            available_commands: A list of all valid command strings.
        """
        self.action_queue = action_queue
        self.model = None
        self.is_listening = False

        # For efficient lookup, we store a normalized set of the commands.
        self.available_commands = {self._normalize_text(cmd) for cmd in available_commands}

        self.audio_queue = queue.Queue()
        self.processing_thread = None
        self.recording_thread = None
        self.chunk_samples = int(self.SAMPLE_RATE * self.CHUNK_DURATION)

        self._load_model()

    def _load_model(self):
        """Loads the Whisper speech recognition model."""
        try:
            logging.info(f"Loading Whisper model: {self.MODEL_SIZE}")
            self.model = whisper.load_model(self.MODEL_SIZE)
            logging.info("Whisper model loaded successfully.")
        except Exception as e:
            logging.error(f"Failed to load Whisper model: {e}")
            raise

    def start_listening(self):
        """Starts the audio recording and processing threads."""
        if self.is_listening:
            return
        self.is_listening = True
        logging.info("Starting voice command listening...")

        self.processing_thread = threading.Thread(target=self._audio_processing_loop)
        self.processing_thread.daemon = True
        self.processing_thread.start()

        self.recording_thread = threading.Thread(target=self._start_audio_recording)
        self.recording_thread.daemon = True
        self.recording_thread.start()

    def stop_listening(self):
        """Stops the audio recording and processing threads."""
        self.is_listening = False
        logging.info("Stopped listening for voice commands.")

    def _normalize_text(self, text: str) -> str:
        """
        Prepares text for matching by converting to lowercase, removing
        punctuation, and trimming whitespace.
        """
        return text.lower().translate(str.maketrans('', '', string.punctuation)).strip()

    def _find_best_match(self, transcribed_text: str) -> Optional[str]:
        """
        Finds the best command match within the transcribed text.

        It prioritizes longer matches to prevent partial matches, e.g.,
        ensuring "volume up" is chosen over "up" if both are present.
        """
        normalized_text = self._normalize_text(transcribed_text)
        best_match = None
        for command in self.available_commands:
            # Use regex to ensure we match whole words to avoid partials
            # (e.g., prevent "copy that" from matching "copy").
            if re.search(r"\b" + re.escape(command) + r"\b", normalized_text):
                if best_match is None or len(command) > len(best_match):
                    best_match = command
        return best_match

    def _start_audio_recording(self):
        """Continuously records audio from the microphone into a queue."""

        def audio_callback(indata, frames, time, status):
            if self.is_listening:
                self.audio_queue.put(indata.copy())

        try:
            with sd.InputStream(
                    callback=audio_callback,
                    channels=1,
                    samplerate=self.SAMPLE_RATE,
                    blocksize=self.chunk_samples,
                    dtype='float32'
            ):
                logging.info("Audio recording started.")
                while self.is_listening:
                    time.sleep(0.1)
        except Exception as e:
            logging.error(f"Audio recording error: {e}")
            self.is_listening = False

    def _audio_processing_loop(self):
        """Continuously processes audio chunks from the queue."""
        while self.is_listening:
            try:
                audio_chunk = self.audio_queue.get(timeout=1.0)
                audio_data = audio_chunk.flatten()

                result = self.model.transcribe(audio_data, fp16=False)
                detected_text = result["text"]

                if detected_text.strip():
                    logging.info(f"Detected speech: '{detected_text.strip()}'")
                    command = self._find_best_match(detected_text)
                    if command:
                        self.action_queue.put(command)

            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Error in audio processing loop: {e}")

    def cleanup(self):
        """Stops listening and ensures all background threads are joined."""
        self.stop_listening()
        # It's crucial to wait for threads to finish to ensure a clean exit.
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join()
        if self.recording_thread and self.recording_thread.is_alive():
            self.recording_thread.join()
        logging.info("Voice commander cleanup completed.")
