import numpy as np
import pytest

pytest.importorskip("flask")
pytest.importorskip("cv2")

import app as webapp  # noqa: E402
from activisor.core import ACTIONS, SignTracker  # noqa: E402


def test_index_page_lists_the_signs():
    r = webapp.app.test_client().get("/")
    assert r.status_code == 200
    assert b"ActiVisor" in r.data and b"thanks" in r.data


class AlwaysThanks:
    def predict(self, x, verbose=0):
        assert x.shape == (1, 30, 1662)
        p = np.full((1, len(ACTIONS)), 0.01)
        p[0, 1] = 0.91
        return p


def test_annotate_runs_mediapipe_and_adds_a_sign_once_window_is_full():
    mp = pytest.importorskip("mediapipe")
    if not hasattr(mp, "solutions"):
        pytest.skip("this mediapipe version has no Holistic API; see requirements.txt")
    frame = np.full((480, 640, 3), 127, np.uint8)
    tracker = SignTracker()
    with mp.solutions.holistic.Holistic(static_image_mode=False) as holistic:
        for _ in range(30):
            out = webapp.annotate(frame, holistic, AlwaysThanks(), tracker, mp)
    assert out.shape == frame.shape
    assert tracker.sentence == ["thanks"]
