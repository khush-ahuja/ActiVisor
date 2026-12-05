"""Flask app that streams the webcam feed with recognised signs.

    python app.py                 # http://localhost:5001
    python app.py --camera 1 --port 8000
"""
import argparse

import cv2
import numpy as np
from flask import Flask, Response, render_template

from activisor.core import ACTIONS, SignTracker, extract_keypoints, load_model, prob_viz

app = Flask(__name__)
config = {"camera": 0, "weights": "action.h5"}


def draw_landmarks(image, results, mp):
    spec = mp.solutions.drawing_utils.DrawingSpec
    draw = mp.solutions.drawing_utils.draw_landmarks
    hol = mp.solutions.holistic
    draw(image, results.face_landmarks, hol.FACEMESH_TESSELATION,
         spec(color=(80, 110, 10), thickness=1, circle_radius=1))
    draw(image, results.pose_landmarks, hol.POSE_CONNECTIONS,
         spec(color=(80, 22, 10), thickness=1, circle_radius=1))
    for hand in (results.left_hand_landmarks, results.right_hand_landmarks):
        draw(image, hand, hol.HAND_CONNECTIONS, spec(color=(121, 22, 76), thickness=1, circle_radius=1))


def annotate(frame, holistic, model, tracker, mp):
    """Runs MediaPipe and the model on one BGR frame and returns the annotated frame."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = holistic.process(rgb)
    image = frame.copy()
    draw_landmarks(image, results, mp)

    if tracker.add_frame(extract_keypoints(results)):
        probs = model.predict(tracker.window(), verbose=0)[0]
        tracker.update(probs)
        image = prob_viz(probs, ACTIONS, image)

    cv2.rectangle(image, (0, 0), (image.shape[1], 40), (245, 117, 16), -1)
    cv2.putText(image, " ".join(tracker.sentence), (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2,
                cv2.LINE_AA)
    return image


def frames():
    import mediapipe as mp

    model = load_model(config["weights"])
    tracker = SignTracker()
    cap = cv2.VideoCapture(config["camera"])
    if not cap.isOpened():
        raise RuntimeError(f"could not open camera {config['camera']}")
    try:
        with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                image = annotate(frame, holistic, model, tracker, mp)
                ok, jpeg = cv2.imencode(".jpg", image)
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
    finally:
        cap.release()


@app.route("/")
def index():
    return render_template("index.html", signs=ACTIONS)


@app.route("/video_feed")
def video_feed():
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--weights", default="action.h5")
    p.add_argument("--port", type=int, default=5001)
    a = p.parse_args()
    config.update(camera=a.camera, weights=a.weights)
    app.run(host="127.0.0.1", port=a.port, threaded=True)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
