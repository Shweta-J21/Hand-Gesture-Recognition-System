"""Hand gesture recognition using OpenCV and MediaPipe.

Features:
- live webcam capture
- hand landmark detection
- simple gesture classification
- overlay labels and FPS display

Requirements:
- opencv-python
- mediapipe
"""

import os
import sys
import time
from typing import List

import cv2

try:
    import mediapipe as mp
except ImportError as exc:
    print("Failed to import MediaPipe. Install dependencies with `pip install -r requirements.txt`.")
    print("If you have NumPy 2.x installed, downgrade to a compatible NumPy version:")
    print("    pip install \"numpy<2\"")
    print("Detailed error:")
    print(exc)
    sys.exit(1)


class GestureRecognizer:
    def __init__(self, detection_confidence: float = 0.7, tracking_confidence: float = 0.7):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.drawing_spec_landmarks = self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3)
        self.drawing_spec_connections = self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def _finger_states(self, hand_landmarks, handedness: str) -> List[bool]:
        landmarks = hand_landmarks.landmark
        fingers = []

        # Thumb: compare x position depending on hand orientation
        if handedness == "Right":
            fingers.append(landmarks[4].x < landmarks[3].x)
        else:
            fingers.append(landmarks[4].x > landmarks[3].x)

        # Index, middle, ring, pinky: tip above pip means finger is extended
        fingers.append(landmarks[8].y < landmarks[6].y)
        fingers.append(landmarks[12].y < landmarks[10].y)
        fingers.append(landmarks[16].y < landmarks[14].y)
        fingers.append(landmarks[20].y < landmarks[18].y)

        return fingers

    def _normalized_distance(self, point1, point2) -> float:
        dx = point1.x - point2.x
        dy = point1.y - point2.y
        return (dx * dx + dy * dy) ** 0.5

    def _thumb_up(self, landmarks) -> bool:
        return landmarks[4].y < landmarks[3].y

    def _thumb_down(self, landmarks) -> bool:
        return landmarks[4].y > landmarks[3].y

    def _finger_tip_distance(self, landmarks, idx1: int, idx2: int) -> float:
        return self._normalized_distance(landmarks[idx1], landmarks[idx2])

    def _is_ok_sign(self, fingers, landmarks) -> bool:
        return self._finger_tip_distance(landmarks, 4, 8) < 0.05 and fingers[2] and fingers[3] and fingers[4]

    def _is_rock_sign(self, fingers) -> bool:
        return fingers[1] and not fingers[2] and not fingers[3] and fingers[4] and not fingers[0]

    def _is_three_sign(self, fingers) -> bool:
        return fingers[1] and fingers[2] and fingers[3] and not fingers[0] and not fingers[4]

    def _is_call_me_sign(self, fingers) -> bool:
        return fingers[0] and not fingers[1] and not fingers[2] and not fingers[3] and fingers[4]

    def classify(self, hand_landmarks, handedness: str) -> str:
        fingers = self._finger_states(hand_landmarks, handedness)
        extended = sum(fingers)
        landmarks = hand_landmarks.landmark

        if extended == 5:
            return "Open Palm"
        if extended == 0:
            return "Fist"
        if self._is_ok_sign(fingers, landmarks):
            return "OK"
        if self._is_call_me_sign(fingers):
            return "Call Me"
        if self._is_rock_sign(fingers):
            return "Rock"
        if self._is_three_sign(fingers):
            return "Three"
        if self._thumb_down(landmarks) and not any([fingers[1], fingers[2], fingers[3], fingers[4]]):
            return "Thumbs Down"
        if fingers[1] and fingers[2] and not fingers[3] and not fingers[4] and not fingers[0]:
            return "Victory"
        if self._thumb_up(landmarks) and not any(fingers[1:]):
            return "Thumbs Up"
        if fingers[1] and not any([fingers[0], fingers[2], fingers[3], fingers[4]]):
            return "Point"

        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        if self._normalized_distance(thumb_tip, index_tip) < 0.07:
            return "Pinch"

        return "Unknown"

    def draw(self, frame, hand_landmarks):
        self.mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self.drawing_spec_landmarks,
            self.drawing_spec_connections,
        )


def main() -> None:
    recognizer = GestureRecognizer(detection_confidence=0.75, tracking_confidence=0.75)
    capture = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)

    if not capture.isOpened():
        print("Unable to open webcam. Please check your camera device.")
        return

    prev_time = time.perf_counter()

    try:
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = recognizer.hands.process(rgb_frame)

            gesture_label = "No hands detected"
            if results.multi_hand_landmarks and results.multi_handedness:
                labels = []
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    label = handedness.classification[0].label
                    gesture = recognizer.classify(hand_landmarks, label)
                    labels.append(f"{label}: {gesture}")
                    recognizer.draw(frame, hand_landmarks)

                gesture_label = " | ".join(labels)

            current_time = time.perf_counter()
            fps = 1 / (current_time - prev_time) if current_time != prev_time else 0.0
            prev_time = current_time

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"Gesture: {gesture_label}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (frame.shape[1] - 140, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Hand Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()



if __name__ == "__main__":
    main()
