import cv2
import sys
import os
import time
import logging
import threading
import rumps
import queue

# --- Local Module Imports ---
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from gesture_detector import GestureDetector
from voice_commander import VoiceCommander
from system_controller import SystemController

# --- Thread-Safe Queues ---
# Queues are used for safe communication between the main app and background threads.
frame_queue = queue.Queue(maxsize=1)
action_queue = queue.Queue(maxsize=5)  # A single queue for both voice and gesture actions.

# --- Global State ---
# Signal threads to stop.
is_running = threading.Event()
is_running.set()


def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller. """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def gesture_processing_loop(action_q: queue.Queue, frame_q: queue.Queue):
    """
    The main loop for the gesture detection thread.

    Initializes the detector and camera, then continuously processes frames,
    placing recognized gestures into the action queue and video frames into
    the frame queue for optional display.
    """
    detector = GestureDetector()
    cap = cv2.VideoCapture(1)  # Use camera index 1 (Mac)
    if not cap.isOpened():
        logging.error("Error: Could not open webcam.")
        return

    last_gesture, last_action_time = "none", time.time()
    cooldown = 1.5  # Prevent rapid-fire gesture commands

    while is_running.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        gesture, annotated_frame = detector.detect_gestures(frame)
        current_time = time.time()

        if gesture != "none" and gesture != last_gesture and current_time - last_action_time > cooldown:
            if not action_q.full():
                action_q.put(gesture)
                last_action_time = current_time

        last_gesture = gesture
        cv2.putText(annotated_frame, f"Gesture: {gesture}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Non-blocking put to the frame queue
        if not frame_q.full():
            frame_q.put_nowait(annotated_frame)

    cap.release()
    detector.release()
    logging.info("Gesture processing loop stopped.")


class GestureApp(rumps.App):
    """
    The main macOS menu bar application class.

    This class sets up the system controller, gesture detector, and voice commander,
    manages their background threads, and processes actions from the shared queue.
    """

    # --- Configuration ---
    GESTURE_TO_COMMAND_MAP = {
        "swipe_left": "back",
        "swipe_right": "next",
        "thumbs_up": "play",
        "volume_up": "volume up",
        "volume_down": "volume down",
        "ok_sign": "open",
        "palm_open": "close",
        "zoom_in": "zoom in",
        "zoom_out": "zoom out",
    }

    # Exclude commands that are unintuitive for voice.
    VOICE_COMMAND_BLACKLIST = {"zoom in", "zoom out"}

    def __init__(self):
        super(GestureApp, self).__init__("Gesture Control", icon=resource_path("icon.png"), quit_button=None)
        self.webcam_visible = False
        self.menu = [
            rumps.MenuItem("Show Webcam Feed", callback=self.toggle_webcam_feed),
            None,
            rumps.MenuItem("Quit", callback=self.clean_up)
        ]

        self.controller = SystemController()
        self.commander = self._initialize_voice_commander()
        self.gesture_thread = None

        self.start_background_services()

        # The main application timer that polls the action queue.
        self.app_timer = rumps.Timer(self.process_actions, 0.03)
        self.app_timer.start()

    def _initialize_voice_commander(self) -> VoiceCommander:
        """Initializes the voice commander with a filtered list of commands."""
        all_commands = self.controller.get_available_commands()
        # Filter out blacklisted commands before passing them to the commander.
        voice_enabled_commands = [cmd for cmd in all_commands if cmd not in self.VOICE_COMMAND_BLACKLIST]
        return VoiceCommander(action_queue=action_queue, available_commands=voice_enabled_commands)

    def start_background_services(self):
        """Starts the gesture and voice recognition threads."""
        self.commander.start_listening()
        self.gesture_thread = threading.Thread(target=gesture_processing_loop, args=(action_queue, frame_queue))
        self.gesture_thread.daemon = True
        self.gesture_thread.start()

    def toggle_webcam_feed(self, sender):
        """Shows or hides the live webcam feed window."""
        self.webcam_visible = not self.webcam_visible
        sender.state = self.webcam_visible
        if not self.webcam_visible:
            cv2.destroyAllWindows()

    def process_actions(self, _):
        """
        This method is called by the timer to process actions and update the UI.
        This is the only place where system commands are executed.
        """
        # Process actions from the shared queue
        try:
            action = action_queue.get_nowait()
            command = self.GESTURE_TO_COMMAND_MAP.get(action, action)  # Look up gesture or use action directly if voice
            rumps.notification("Action Detected", f"'{command.title()}'", "")
            self.controller.execute_command(command)
        except queue.Empty:
            pass  # No action to process

        # Update webcam feed if visible
        if self.webcam_visible:
            try:
                frame = frame_queue.get_nowait()
                cv2.imshow("Gesture Control Feed", frame)
                cv2.waitKey(1)
            except queue.Empty:
                pass  # No new frame to display

    def clean_up(self, _):
        """Gracefully shuts down all components of the application."""
        logging.info("Shutting down...")
        is_running.clear()  # Signal all threads to stop

        self.commander.cleanup()
        if self.gesture_thread and self.gesture_thread.is_alive():
            self.gesture_thread.join()

        cv2.destroyAllWindows()
        rumps.quit_application()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    GestureApp().run()
