import sys
import os
import time
import queue

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.voice_commander import VoiceCommander
from src.system_controller import SystemController


def main():
    print("Starting Voice Control System Test...")
    print("Press Ctrl+C to quit.")

    action_queue = queue.Queue()

    try:
        # Pass the queue to the commander, so it can send actions back.
        commander = VoiceCommander(model_size="base", action_queue=action_queue)
        controller = SystemController()
    except Exception as e:
        print(f"Error: Failed to initialize components: {e}")
        return

    # Register the available command strings with the commander.
    for command in controller.command_map.keys():
        commander.add_command(command)

    print("\nSystem is listening for the following commands:")
    for command in sorted(controller.command_map.keys()):
        print(f"  - '{command}'")

    print("\nSay a command...")
    commander.start_listening()

    try:
        # This loop now checks the queue for commands detected by the
        # background thread.
        while True:
            try:
                command = action_queue.get_nowait()
                print(f"\nCommand '{command}' detected. Executing...")
                controller.execute_command(command)
            except queue.Empty:
                # No command detected, wait briefly.
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Shutting down...")
    finally:
        # Ensure resources are cleaned up properly on exit.
        commander.cleanup()
        print("Cleanup completed.")


if __name__ == "__main__":
    main()
