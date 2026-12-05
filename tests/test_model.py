from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
h5py = pytest.importorskip("h5py")

from activisor.core import ACTIONS, N_KEYPOINTS, SEQUENCE_LENGTH, load_model  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[1] / "action.h5"


@pytest.fixture(scope="module")
def model():
    return load_model(WEIGHTS)


def test_trained_weights_load_into_the_architecture(model):
    with h5py.File(WEIGHTS) as f:
        saved = f["model_weights/lstm_6/lstm_6/lstm_cell/kernel:0"][()]
    assert np.allclose(model.layers[0].get_weights()[0], saved)


def test_prediction_is_a_distribution_over_the_signs(model):
    x = np.random.default_rng(0).uniform(0, 1, (2, SEQUENCE_LENGTH, N_KEYPOINTS)).astype("float32")
    p = model.predict(x, verbose=0)
    assert p.shape == (2, len(ACTIONS))
    assert np.allclose(p.sum(1), 1, atol=1e-5)
