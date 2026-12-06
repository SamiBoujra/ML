"""ROI extraction and fusion rules on small inputs with known answers."""

import numpy as np
import pytest
from PIL import Image

from cardetector.evaluation import softmax
from cardetector.fusion import auroc, entropy, fit_linear, fit_loglinear, linear_pool, loglinear_logits
from cardetector.roi import expand, make_roi


def test_expand_and_clip():
    assert expand((10, 20, 30, 60), 0.1, 100, 100) == (8, 16, 32, 64)
    assert expand((0, 0, 100, 50), 0.2, 100, 50) == (0, 0, 100, 50)


def test_roi_modes():
    img = Image.new("RGB", (200, 100), (255, 0, 0))
    assert make_roi(img, (50, 25, 150, 75), "crop", 0.0, 384).size == (100, 50)
    lb = make_roi(img, (50, 25, 150, 75), "letterbox", 0.0, 384)
    assert lb.size == (384, 384) and lb.getpixel((5, 5)) == (128, 128, 128) and lb.getpixel((192, 192)) == (255, 0, 0)
    m = make_roi(img, (50, 25, 150, 75), "mask", 0.0, 384)
    assert m.size == (200, 100) and m.getpixel((10, 10)) == (128, 128, 128) and m.getpixel((100, 50)) == (255, 0, 0)
    assert make_roi(img, np.full(4, np.nan), "crop", 0.1, 384) is img      # no box -> full image


def test_entropy_and_pools():
    P = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert np.allclose(entropy(P), [0.0, np.log(2)])
    A, B = np.array([[0.9, 0.1]]), np.array([[0.2, 0.8]])
    assert np.allclose(linear_pool(A, B, 0.5), [[0.55, 0.45]])
    q = softmax(loglinear_logits(A, B, 0.5))
    expected = np.sqrt(A * B) / np.sqrt(A * B).sum()
    assert np.allclose(q, expected)


def test_fusion_weights_prefer_informative_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 3000)
    good = softmax(np.eye(5)[y] * 3 + rng.normal(size=(3000, 5)))      # informative
    noise = softmax(rng.normal(size=(3000, 5)))                         # useless
    assert fit_linear(good, noise, y) > 0.8
    w, _ = fit_loglinear(good, noise, y)
    assert w > 0.8


def test_auroc():
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert auroc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5
    assert auroc(np.array([0.9, 0.1, 0.4, 0.3]), np.array([1, 0, 1, 0])) == pytest.approx(1.0)
