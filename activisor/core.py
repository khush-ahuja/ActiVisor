"""Keypoint extraction, the LSTM model and the rolling-window sign tracker.

Nothing here opens a camera, so it can be tested offline. MediaPipe and OpenCV
are only needed by app.py; TensorFlow only by build_model/load_model.
"""
from collections import deque

import numpy as np

ACTIONS = ["hello", "thanks", "Father", "Mother", "Yes", "No", "Help", "A", "B", "C"]
SEQUENCE_LENGTH = 30  # frames per prediction window
THRESHOLD = 0.8  # minimum probability before a sign is shown
MAX_WORDS = 5  # recognised signs kept on screen

POSE, FACE, HAND = 33, 468, 21
N_KEYPOINTS = POSE * 4 + FACE * 3 + 2 * HAND * 3  # 1,662 values per frame

COLORS = [(245, 117, 16), (117, 245, 16), (16, 117, 245), (255, 0, 0), (0, 255, 0),
          (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (128, 128, 128)]


def _flat(landmarks, n, with_visibility=False):
    if landmarks is None:
        return np.zeros(n * (4 if with_visibility else 3))
    if with_visibility:
        return np.array([[p.x, p.y, p.z, p.visibility] for p in landmarks.landmark]).flatten()
    return np.array([[p.x, p.y, p.z] for p in landmarks.landmark]).flatten()


def extract_keypoints(results) -> np.ndarray:
    """MediaPipe Holistic results -> 1,662 values: pose, face, left hand, right hand.

    Missing parts are zero-filled so every frame has the same length, in the same
    order the model was trained on.
    """
    return np.concatenate([
        _flat(results.pose_landmarks, POSE, with_visibility=True),
        _flat(results.face_landmarks, FACE),
        _flat(results.left_hand_landmarks, HAND),
        _flat(results.right_hand_landmarks, HAND),
    ])


class SignTracker:
    """Keeps the last 30 frames and the recognised sentence.

    A sign is added only when its probability is above the threshold and it
    differs from the previous sign, so holding a sign doesn't repeat it.
    """

    def __init__(self, actions=ACTIONS, threshold=THRESHOLD, length=SEQUENCE_LENGTH, max_words=MAX_WORDS):
        self.actions, self.threshold, self.max_words = list(actions), threshold, max_words
        self.frames = deque(maxlen=length)
        self.sentence: list[str] = []

    def add_frame(self, keypoints) -> bool:
        """Adds a frame; returns True once the window is full."""
        self.frames.append(np.asarray(keypoints, dtype=np.float32))
        return len(self.frames) == self.frames.maxlen

    def window(self) -> np.ndarray:
        """Model input of shape (1, 30, 1662)."""
        return np.expand_dims(np.stack(self.frames), axis=0)

    def update(self, probs) -> str | None:
        """Records the model's output; returns the sign if one was added."""
        best = int(np.argmax(probs))
        if probs[best] <= self.threshold:
            return None
        sign = self.actions[best]
        if self.sentence and self.sentence[-1] == sign:
            return None
        self.sentence = (self.sentence + [sign])[-self.max_words:]
        return sign


def prob_viz(probs, actions, frame, colors=COLORS):
    """Draws one bar per sign, as long as its probability."""
    import cv2

    out = frame.copy()
    for i, p in enumerate(probs):
        cv2.rectangle(out, (0, 60 + i * 40), (int(p * 100), 90 + i * 40), colors[i % len(colors)], -1)
        cv2.putText(out, actions[i], (0, 85 + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return out


def build_model(n_classes=len(ACTIONS)):
    """3-layer LSTM over (30, 1662) keypoint sequences, as trained in the notebook."""
    from tensorflow.keras import Input, Sequential
    from tensorflow.keras.layers import LSTM, Dense

    return Sequential([
        Input((SEQUENCE_LENGTH, N_KEYPOINTS)),
        LSTM(64, return_sequences=True, activation="relu"),
        LSTM(128, return_sequences=True, activation="relu"),
        LSTM(64, activation="relu"),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(n_classes, activation="softmax"),
    ])


def load_model(weights="action.h5"):
    """Builds the network and loads the trained weights.

    The weights were saved with TensorFlow 2.14; newer Keras can't rebuild that
    saved config, so the architecture is defined here and only weights are loaded.
    """
    model = build_model()
    model.load_weights(weights)
    return model
