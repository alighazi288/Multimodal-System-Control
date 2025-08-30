import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.gesture_detector import GestureDetector


@pytest.fixture
def detector() -> GestureDetector:
    return GestureDetector()


@pytest.fixture
def mock_landmarks():
    class MockLandmark:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

    class MockLandmarks:
        def __init__(self, num_landmarks=21):
            self.landmark = [MockLandmark(0.5, 0.5, 0.0) for _ in range(num_landmarks)]

    return MockLandmarks()


def test_gesture_detector_initialization(detector: GestureDetector):
    assert isinstance(detector, GestureDetector)
    assert detector.gesture_cooldown > 0
    assert detector.trajectory_length > 0
    assert detector.swipe_threshold > 0
    assert 'thumb_tip' in detector.LANDMARK_INDICES


def test_landmark_coordinate_extraction(detector: GestureDetector, mock_landmarks):
    coords = detector._get_landmark_coords(mock_landmarks)
    assert isinstance(coords, dict)
    assert len(coords) == len(detector.LANDMARK_INDICES)
    assert 'wrist' in coords
    assert isinstance(coords['wrist'], tuple) and len(coords['wrist']) == 3


def test_gesture_classification_methods_exist(detector: GestureDetector):
    assert hasattr(detector, '_is_thumbs_up')
    assert hasattr(detector, '_is_palm_open')
    assert hasattr(detector, '_is_ok_sign')
    assert hasattr(detector, '_detect_volume_gesture')
    assert hasattr(detector, '_detect_zoom_gesture')
    assert hasattr(detector, '_is_swipe_left')
    assert hasattr(detector, '_is_swipe_right')


def test_available_gestures_list(detector: GestureDetector):
    available_gestures = detector.get_available_gestures()
    expected_gestures = [
        "swipe_left", "swipe_right", "zoom_in", "zoom_out",
        "volume_up", "volume_down", "thumbs_up", "palm_open", "ok_sign"
    ]
    assert isinstance(available_gestures, list)
    assert set(available_gestures) == set(expected_gestures)
