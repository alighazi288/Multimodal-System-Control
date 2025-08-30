import cv2
import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.gesture_detector import GestureDetector
from src.system_controller import SystemController


def main():
    detector = GestureDetector()
    controller = SystemController()

    gesture_map = {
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

    # Note: Camera index '1' may need to be changed to '0' on some systems
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Live Gesture System Test. Press 'q' in the webcam window to quit.")

    last_gesture = "none"
    last_action_time = time.time()
    cooldown = 1.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gesture, annotated_frame = detector.detect_gestures(frame)

            current_time = time.time()
            if gesture != "none" and gesture != last_gesture:
                if current_time - last_action_time > cooldown:
                    if gesture in gesture_map:
                        command = gesture_map[gesture]
                        print(f"Detected: '{gesture}' -> Running: '{command}'")
                        controller.execute_command(command)
                        last_action_time = current_time
                last_gesture = gesture

            cv2.putText(annotated_frame, f"Gesture: {gesture}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Gesture System Test", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        print("\nClosing test.")
        cap.release()
        cv2.destroyAllWindows()
        detector.release()


if __name__ == "__main__":
    main()
