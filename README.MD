# Gesture and Voice–Based OS Controller

<p align="center">
  <img src="icon.png" alt="Project Icon" width="150">
</p>

<p align="center">
  <strong>A macOS menu bar application for seamless computer control using concurrent hand gesture and voice command recognition.</strong>
</p>

<p align="center">
    <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python" alt="Python Version">
    <img src="https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv" alt="OpenCV">
    <img src="https://img.shields.io/badge/MediaPipe-0.10-red?style=for-the-badge&logo=google" alt="MediaPipe">
    <img src="https://img.shields.io/badge/Whisper-OpenAI-purple?style=for-the-badge&logo=openai" alt="Whisper">
    <img src="https://img.shields.io/badge/Platform-macOS-lightgrey?style=for-the-badge&logo=apple" alt="macOS">
</p>

---

### 🎯 Project Purpose

This project was built to demonstrate a robust, real-world application of multimodal AI interfaces. It showcases advanced skills in:
- **Concurrent Processing:** Using Python's `threading` and `queue` modules to manage multiple real-time data streams (webcam, microphone) without blocking the main UI thread.
- **AI/ML Model Integration:** Implementing and optimizing pre-trained models like Google's MediaPipe for gesture recognition and OpenAI's Whisper for high-accuracy speech-to-text.
- **System-Level Control:** Creating an abstraction layer that translates recognized commands into OS-level actions (`pyautogui`), enabling control over any application.
- **Software Architecture:** Designing a modular and decoupled system where components for detection, command processing, and system control are independent and reusable.
- **Native Application Development:** Building a polished user experience with a native macOS menu bar app using `rumps`.

---

### Features

- **Real-time Gesture Control:** Uses MediaPipe for high-fidelity hand tracking and gesture classification.
- **Robust Voice Commands:** Employs OpenAI's Whisper model for accurate and fast speech recognition.
- **Concurrent Multimodal Input:** Processes gesture and voice commands in parallel for a seamless, responsive experience.
- **Cross-Application System Control:** A flexible command mapper can control any application that responds to standard keyboard shortcuts.
- **Native macOS Experience:** Runs as a lightweight, unobtrusive menu bar application.
- **Gesture Stabilization:** A custom buffer prevents flickering and false positives from unintended movements.

---

### Available Commands

The application can understand the following gestures and voice commands, which are mapped to common system actions.

| Action             | Gesture         | Voice Command Keywords |
| ------------------ | --------------- | ---------------------- |
| **Navigation**     |                 |                        |
| Go Forward         | `Swipe Right`   | `next`, `forward`      |
| Go Back            | `Swipe Left`    | `back`, `previous`     |
| Close Tab/Window   | `Palm Open`     | `close`, `exit`        |
| Confirm/Open       | `OK Sign`       | `open`, `enter`        |
| **Media Control**  |                 |                        |
| Play / Pause       | `Thumbs Up`     | `play`, `pause`        |
| Volume Up          | `Volume Up`     | `volume up`            |
| Volume Down        | `Volume Down`   | `volume down`          |
| Mute               | *(none)*        | `mute`                 |
| Next Track         | *(none)*        | `skip`                 |
| Previous Track     | *(none)*        | `repeat`               |
| **System & Apps**  |                 |                        |
| Zoom In            | `Zoom In`       | `zoom in`              |
| Zoom Out           | `Zoom Out`      | `zoom out`             |
| Copy               | *(none)*        | `copy`                 |
| Paste              | *(none)*        | `paste`                |
| Save               | *(none)*        | `save`                 |

---

### Using the App
- The application icon will appear in your macOS menu bar.
- Click the icon to see a menu with options to **Show/Hide the Webcam Feed** or **Quit** the application.
- The app will listen for gestures and voice commands in the background.

---

### 🛠️ How It Works

The project's core is its multithreaded architecture, ensuring that high-latency AI/ML operations do not block the UI.

- **Main Thread:** Runs the `rumps` macOS application and the main event loop, remaining responsive at all times.
- **Gesture Thread:** A dedicated background thread captures the webcam feed, processes frames with MediaPipe to classify gestures, and places recognized commands into a queue.
- **Voice Thread:** Another background thread continuously listens to the microphone, uses Whisper to transcribe speech, and places recognized commands into a separate queue.
- **System Controller:** The main thread reads from these thread-safe queues and uses the `SystemController` module to translate the abstract command (e.g., "next") into a concrete OS action (e.g., pressing the `right arrow` key).

This decoupled design prevents race conditions and ensures a smooth user experience.

---

### 📁 Project Structure
```
Gestures/
├── src/                      # Source code for core modules
│   ├── gesture_detector.py   # Handles webcam input and gesture classification
│   ├── voice_commander.py    # Handles microphone input and speech-to-text
│   └── system_controller.py  # Translates commands to OS-level actions
├── tests                     # Various testing scripts
├── main.py                   # Main application entry point (rumps app)
├── requirements.txt          # Python dependencies
├── icon.png                  # Application icon
└── README.md                 # This file
```