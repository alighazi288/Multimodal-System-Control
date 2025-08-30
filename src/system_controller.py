import pyautogui
import platform
import logging
import subprocess


class SystemController:
    """
    Translates abstract commands into OS-specific keyboard shortcuts.

    This class acts as a hardware abstraction layer, decoupling the gesture and
    voice detectors from the specific commands needed to control the OS.
    It includes special handling for macOS media keys via AppleScript for
    maximum compatibility with applications like Spotify.
    """

    def __init__(self):
        """Initializes the controller and sets the OS-specific modifier key."""
        self.os_type = platform.system()
        self.modifier_key = 'command' if self.os_type == 'Darwin' else 'ctrl'

        # The command map defines all possible actions the application can perform.
        self._command_map = {
            # --- Navigation ---
            "next": "right",
            "back": "left",
            "forward": [self.modifier_key, 'right'],
            "previous": [self.modifier_key, 'left'],
            "tab": "tab",
            "switch": ['ctrl', 'tab'],
            "close": [self.modifier_key, 'w'],
            "exit": "esc",

            # --- Media Control ---
            "play": "space",
            "pause": "space",
            "skip": "nexttrack",
            "repeat": "prevtrack",
            "volume up": "volumeup",
            "volume down": "volumedown",
            "mute": "volumemute",

            # --- System / Utility ---
            "search": [self.modifier_key, 'f'],
            "create": [self.modifier_key, 't'],  # New tab
            "open": "enter",
            "save": [self.modifier_key, 's'],
            "copy": [self.modifier_key, 'c'],
            "paste": [self.modifier_key, 'v'],
            "undo": [self.modifier_key, 'z'],
            "redo": [self.modifier_key, 'y'],
            "zoom in": [self.modifier_key, '+'],
            "zoom out": [self.modifier_key, '-'],
        }
        logging.info(f"SystemController initialized for {self.os_type}.")

    def _execute_mac_media_command(self, command: str):
        """
        Handles special media commands on macOS using direct AppleScript
        for system-wide control of volume and common media applications.
        """
        script = ""
        if command == "mute":
            script = 'set volume output muted not (output muted of (get volume settings))'
        elif command == "volume up":
            script = 'set volume output volume (output volume of (get volume settings) + 10)'
        elif command == "volume down":
            script = 'set volume output volume (output volume of (get volume settings) - 10)'
        elif command == "skip":
            script = ('if application "Spotify" is running then\n tell application "Spotify" to next track\n else if '
                      'application "Music" is running then\n tell application "Music" to next track\n end if')
        elif command == "repeat":
            script = ('if application "Spotify" is running then\n tell application "Spotify" to previous track\n else '
                      'if application "Music" is running then\n tell application "Music" to previous track\n end if')

        if script:
            try:
                subprocess.run(['osascript', '-e', script], check=True)
            except Exception as e:
                logging.error(f"Failed to execute macOS media command '{command}': {e}")

    def execute_command(self, command: str):
        """
        Executes a command by simulating the appropriate key presses.
        It includes a special path for macOS media keys.
        """
        command = command.lower()

        # On macOS, certain media keys are best handled by AppleScript.
        mac_media_keys = ["volume up", "volume down", "mute", "skip", "repeat"]
        if self.os_type == 'Darwin' and command in mac_media_keys:
            logging.info(f"Executing macOS specific media command: {command}")
            self._execute_mac_media_command(command)
            return

        if command not in self._command_map:
            logging.warning(f"Command '{command}' not found in controller map.")
            return

        keys = self._command_map[command]
        logging.info(f"Executing OS command '{command}' -> Pressing '{keys}'")
        try:
            if isinstance(keys, list):
                pyautogui.hotkey(*keys)
            else:
                pyautogui.press(keys)
        except Exception as e:
            logging.error(f"Failed to execute command '{command}': {e}")

    def get_available_commands(self) -> list:
        """Returns a list of all registered command names."""
        return list(self._command_map.keys())
