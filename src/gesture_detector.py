import cv2
import mediapipe as mp
import numpy as np
import time
from typing import Tuple, Dict, List, Optional


class GestureDetector:
    """
    Processes webcam frames to detect and stabilize a set of hand gestures.
    """
    # --- Configuration Constants ---
    # These values are grouped here for easy tuning.
    TRAJECTORY_LENGTH = 10
    GESTURE_BUFFER_SIZE = 3
    GESTURE_COOLDOWN_S = 0.1
    SWIPE_THRESHOLD = 0.08
    ZOOM_SENSITIVITY = 0.02
    OK_SIGN_THRESHOLD = 0.05

    # --- MediaPipe Landmark Indices ---
    LANDMARK = {
        'thumb_tip': 4, 'thumb_ip': 3,
        'index_tip': 8, 'index_pip': 6,
        'middle_tip': 12, 'middle_pip': 10,
        'ring_tip': 16, 'ring_pip': 14,
        'pinky_tip': 20, 'pinky_pip': 18,
        'wrist': 0
    }

    def __init__(self):
        """Initializes MediaPipe Hands and gesture detection state."""
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.finger_trajectory: List[Dict] = []
        self.gesture_buffer: List[str] = []
        self.last_gesture_time = 0
        self.last_stable_gesture = "none"

    def detect_gestures(self, frame: np.ndarray) -> Tuple[str, np.ndarray]:
        """
        The main detection method. Processes a single frame to find a gesture.

        Returns:
            A tuple containing the stable gesture name (str) and the annotated
            frame (np.ndarray).
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        annotated_frame = frame.copy()
        current_gesture = "none"

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            self.mp_drawing.draw_landmarks(
                annotated_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
            self._update_trajectory(hand_landmarks)
            current_gesture = self._classify_gesture(hand_landmarks)
        else:
            # If no hand is detected, clear the buffer to prevent a gesture
            # from getting "stuck".
            self.gesture_buffer = []

        self.last_stable_gesture = self._get_stable_gesture(current_gesture)
        return self.last_stable_gesture, annotated_frame

    def _update_trajectory(self, landmarks):
        """Maintains a recent history of key landmark positions."""
        coords = self._get_landmark_coords(landmarks)
        self.finger_trajectory.append({
            'wrist': coords['wrist'],
            'thumb_tip': coords['thumb_tip'],
            'index_tip': coords['index_tip'],
            'center_pos': (
                (coords['index_tip'][0] + coords['middle_tip'][0]) / 2,
                (coords['index_tip'][1] + coords['middle_tip'][1]) / 2
            )
        })
        if len(self.finger_trajectory) > self.TRAJECTORY_LENGTH:
            self.finger_trajectory.pop(0)

    def _classify_gesture(self, landmarks) -> str:
        """
        Determines the current gesture by checking possibilities in order
        of priority (dynamic gestures first).
        """
        # Enforce a cooldown to prevent rapid, unstable gesture switching.
        if time.time() - self.last_gesture_time < self.GESTURE_COOLDOWN_S:
            return "none"

        coords = self._get_landmark_coords(landmarks)
        gesture_detected = "none"

        # Dynamic gestures require movement, so they are checked first.
        dynamic_checks = [
            self._detect_volume_gesture,
            self._detect_zoom_gesture,
            self._is_swipe
        ]
        for func in dynamic_checks:
            gesture = func(coords)
            if gesture != "none":
                gesture_detected = gesture
                break

        # If no dynamic gesture was found, check for static poses.
        if gesture_detected == "none":
            static_checks = {
                "thumbs_up": self._is_thumbs_up,
                "palm_open": self._is_palm_open,
                "ok_sign": self._is_ok_sign
            }
            for name, func in static_checks.items():
                if func(coords):
                    gesture_detected = name
                    break

        if gesture_detected != "none":
            self.last_gesture_time = time.time()

        return gesture_detected

    def _get_stable_gesture(self, current_gesture: str) -> str:
        """
        Stabilizes gesture detection by using a buffer to find the most
        common recent gesture.
        """
        if current_gesture != "none":
            self.gesture_buffer.append(current_gesture)

        if len(self.gesture_buffer) > self.GESTURE_BUFFER_SIZE:
            self.gesture_buffer.pop(0)

        # A gesture is considered "stable" if it appears at least twice
        # in the buffer.
        if self.gesture_buffer:
            most_common = max(set(self.gesture_buffer), key=self.gesture_buffer.count)
            if self.gesture_buffer.count(most_common) >= 2:
                return most_common

        return "none"

    def _get_landmark_coords(self, landmarks) -> Dict[str, Tuple[float, float, float]]:
        """Extracts (x, y, z) coordinates for all required landmarks."""
        coords = {}
        for name, idx in self.LANDMARK.items():
            lm = landmarks.landmark[idx]
            coords[name] = (lm.x, lm.y, lm.z)
        return coords

    # --- Dynamic Gesture Logic ---

    def _detect_volume_gesture(self, coords: dict) -> str:
        # Check for the "two fingers up" posture.
        posture_correct = (
                coords['index_tip'][1] < coords['index_pip'][1] and
                coords['middle_tip'][1] < coords['middle_pip'][1] and
                coords['ring_tip'][1] > coords['ring_pip'][1] and
                coords['pinky_tip'][1] > coords['pinky_pip'][1]
        )
        if not posture_correct:
            return "none"

        # Check for vertical movement of the two fingertips.
        if len(self.finger_trajectory) < 3: return "none"
        recent_y = [p['center_pos'][1] for p in self.finger_trajectory[-3:]]
        movement = recent_y[-1] - recent_y[0]

        if abs(movement) > self.SWIPE_THRESHOLD / 2:
            return "volume_up" if movement < 0 else "volume_down"
        return "none"

    def _detect_zoom_gesture(self, coords: dict) -> str:
        # Check for the "pinch" posture (thumb and index finger extended).
        posture_correct = (
                coords['thumb_tip'][1] < coords['thumb_ip'][1] and
                coords['index_tip'][1] < coords['index_pip'][1] and
                coords['middle_tip'][1] > coords['middle_pip'][1] and
                coords['ring_tip'][1] > coords['ring_pip'][1] and
                coords['pinky_tip'][1] > coords['pinky_pip'][1]
        )
        if not posture_correct:
            return "none"

        # Check if the distance between thumb and index has changed.
        if len(self.finger_trajectory) < 5: return "none"
        current_dist = np.linalg.norm(np.array(coords['thumb_tip']) - np.array(coords['index_tip']))
        prev_dist = np.linalg.norm(
            np.array(self.finger_trajectory[-5]['thumb_tip']) -
            np.array(self.finger_trajectory[-5]['index_tip'])
        )
        dist_change = current_dist - prev_dist

        if abs(dist_change) > self.ZOOM_SENSITIVITY:
            return "zoom_in" if dist_change > 0 else "zoom_out"
        return "none"

    def _is_swipe(self, coords: dict) -> str:
        """Detects horizontal movement of the entire hand."""
        if len(self.finger_trajectory) < 5: return "none"

        recent_x = [p['wrist'][0] for p in self.finger_trajectory[-5:]]
        movement = recent_x[-1] - recent_x[0]

        if movement < -self.SWIPE_THRESHOLD:
            return "swipe_left"
        if movement > self.SWIPE_THRESHOLD:
            return "swipe_right"
        return "none"

    # --- Static Gesture Logic ---

    def _is_thumbs_up(self, coords: dict) -> bool:
        return (
                coords['thumb_tip'][1] < coords['thumb_ip'][1] and
                coords['index_tip'][1] > coords['index_pip'][1] and
                coords['middle_tip'][1] > coords['middle_pip'][1] and
                coords['ring_tip'][1] > coords['ring_pip'][1] and
                coords['pinky_tip'][1] > coords['pinky_pip'][1]
        )

    def _is_palm_open(self, coords: dict) -> bool:
        # To be a stable open palm, the hand should not be moving horizontally.
        if len(self.finger_trajectory) >= 3:
            recent_x = [p['wrist'][0] for p in self.finger_trajectory[-3:]]
            if abs(recent_x[-1] - recent_x[0]) > 0.04:
                return False

        return (
                coords['index_tip'][1] < coords['index_pip'][1] and
                coords['middle_tip'][1] < coords['middle_pip'][1] and
                coords['ring_tip'][1] < coords['ring_pip'][1] and
                coords['pinky_tip'][1] < coords['pinky_pip'][1]
        )

    def _is_ok_sign(self, coords: dict) -> bool:
        # Check if thumb and index tips are close together.
        distance = np.linalg.norm(np.array(coords['thumb_tip']) - np.array(coords['index_tip']))

        other_fingers_extended = (
                coords['middle_tip'][1] < coords['middle_pip'][1] and
                coords['ring_tip'][1] < coords['ring_pip'][1] and
                coords['pinky_tip'][1] < coords['pinky_pip'][1]
        )
        return distance < self.OK_SIGN_THRESHOLD and other_fingers_extended

    def release(self):
        """Releases the MediaPipe Hands resources."""
        self.hands.close()
