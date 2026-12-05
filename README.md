# ActiVisor

[![tests](https://github.com/khush-ahuja/ActiVisor/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/ActiVisor/actions/workflows/tests.yml)

Real-time sign recognition from a webcam: MediaPipe Holistic tracks the body, face and hands, and an LSTM classifies short sequences of keypoints into signs, shown as on-screen text for deaf and hard-of-hearing users.

## How it works

```
webcam frame ─► MediaPipe Holistic ─► 1,662 keypoints per frame (pose, face, both hands)
                                              │
                         last 30 frames ──────┘
                                              ▼
                     LSTM(64) ─► LSTM(128) ─► LSTM(64) ─► Dense ─► softmax over 10 signs
```

- **Signs:** hello, thanks, father, mother, yes, no, help, A, B, C
- **Data:** 30 recorded sequences per sign, 30 frames each, stored as NumPy keypoint arrays
- **Model:** 3-layer LSTM in TensorFlow/Keras, trained with categorical cross-entropy
- **Real time:** a rolling 30-frame window is classified every frame; a prediction is shown only above 0.8 confidence
- **App:** a Flask app streams the annotated webcam feed with the recognised signs

## Run it

Needs Python 3.10–3.12 (MediaPipe's Holistic API was removed in 0.10.30, so it is pinned to 0.10.21) and a webcam.

```bash
pip install -r requirements.txt
python app.py            # open http://localhost:5001
```

`python app.py --camera 1 --port 8000` picks another camera or port.

## Files

| File | What it does |
|---|---|
| `activisor/core.py` | keypoint extraction, the LSTM, and the rolling-window tracker (threshold, de-duplication, last 5 signs) |
| `app.py`, `templates/index.html` | Flask app that streams the annotated webcam feed |
| `Action Detection .ipynb` | keypoint extraction, data collection, training |
| `Real_Time Testing.ipynb` | live webcam inference in an OpenCV window |
| `app.py.ipynb`, `camera.py.ipynb` | earlier notebook drafts of the app, kept for history |
| `action.h5` | trained weights, loaded into the architecture in `core.py` |
| `action.keras` | weights from a separate training run, in Keras format (the app uses `action.h5`) |
| `tests/` | keypoint layout, tracker logic, weight loading, and one end-to-end frame pass through MediaPipe |

## Status

Early prototype trained on a small self-recorded dataset, so it works best for the recording signer and setting. Next steps: more signers and samples per sign, a held-out signer for testing, and a hand-only feature set to cut the 1,662-value input.

## Tests

`pytest` runs offline; GitHub Actions runs them on Python 3.10–3.12.

## Tech

Python · OpenCV · MediaPipe · TensorFlow/Keras · scikit-learn · Flask

## License

MIT
