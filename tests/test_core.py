from types import SimpleNamespace

import numpy as np
import pytest

from activisor.core import ACTIONS, N_KEYPOINTS, SignTracker, extract_keypoints


def lm(n, value, visibility=None):
    pts = [SimpleNamespace(x=value, y=value, z=value, visibility=visibility) for _ in range(n)]
    return SimpleNamespace(landmark=pts)


def results(pose=None, face=None, left=None, right=None):
    return SimpleNamespace(pose_landmarks=pose, face_landmarks=face,
                           left_hand_landmarks=left, right_hand_landmarks=right)


def test_keypoint_vector_is_1662_long_and_zero_filled_when_nothing_detected():
    k = extract_keypoints(results())
    assert N_KEYPOINTS == 1662 and k.shape == (1662,)
    assert not k.any()


def test_keypoints_keep_training_order_pose_face_left_right():
    k = extract_keypoints(results(pose=lm(33, 0.1, 0.9), face=lm(468, 0.2), left=lm(21, 0.3), right=lm(21, 0.4)))
    pose, face, left, right = k[:132], k[132:1536], k[1536:1599], k[1599:]
    assert np.allclose(pose.reshape(33, 4)[:, :3], 0.1) and np.allclose(pose.reshape(33, 4)[:, 3], 0.9)
    assert np.allclose(face, 0.2) and np.allclose(left, 0.3) and np.allclose(right, 0.4)


def test_missing_hand_is_zero_filled_without_shifting_the_other():
    k = extract_keypoints(results(right=lm(21, 0.5)))
    assert not k[1536:1599].any() and np.allclose(k[1599:], 0.5)


def onehot(i, p=0.95):
    v = np.full(len(ACTIONS), (1 - p) / (len(ACTIONS) - 1))
    v[i] = p
    return v


def test_window_fills_after_30_frames_and_slides():
    t = SignTracker()
    assert not any(t.add_frame(np.full(N_KEYPOINTS, i)) for i in range(29))
    assert t.add_frame(np.full(N_KEYPOINTS, 29))
    t.add_frame(np.full(N_KEYPOINTS, 30))
    w = t.window()
    assert w.shape == (1, 30, N_KEYPOINTS) and w[0, 0, 0] == 1 and w[0, -1, 0] == 30


def test_signs_below_threshold_are_ignored():
    t = SignTracker()
    assert t.update(onehot(0, p=0.8)) is None and t.sentence == []


def test_held_sign_is_not_repeated_but_returns_after_another_sign():
    t = SignTracker()
    assert t.update(onehot(0)) == "hello"
    assert t.update(onehot(0)) is None
    assert t.update(onehot(1)) == "thanks"
    assert t.update(onehot(0)) == "hello"
    assert t.sentence == ["hello", "thanks", "hello"]


def test_sentence_keeps_last_five_signs():
    t = SignTracker()
    for i in range(7):
        t.update(onehot(i))
    assert t.sentence == ACTIONS[2:7]


def test_prob_viz_draws_on_a_copy():
    pytest.importorskip("cv2")
    from activisor.core import prob_viz

    frame = np.zeros((480, 640, 3), np.uint8)
    out = prob_viz(onehot(3), ACTIONS, frame)
    assert out.shape == frame.shape and out.any() and not frame.any()
