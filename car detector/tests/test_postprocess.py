"""CPU-only unit tests for the logic most likely to hide silent bugs."""

import numpy as np
import pytest
import torch

from ovdbench.detectors.base import Detections
from ovdbench.detectors.hf_detectors import build_grounding_prompt, chunk_vocabulary
from ovdbench.detectors.postprocess import clip_boxes, cxcywh_to_xyxy, topk_detections


def test_cxcywh_to_xyxy():
    b = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
    assert torch.allclose(cxcywh_to_xyxy(b), torch.tensor([[0.4, 0.3, 0.6, 0.7]]))


def test_topk_selects_query_class_pairs():
    scores = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.05, 0.3]])
    boxes = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    det = topk_detections(scores, boxes, k=3)
    np.testing.assert_allclose(det.scores, [0.9, 0.8, 0.3], rtol=1e-6)
    np.testing.assert_array_equal(det.labels, [1, 0, 1])
    np.testing.assert_array_equal(det.boxes[:, 0], [0, 4, 8])  # query 0, 1, 2


def test_topk_threshold_and_k_larger_than_pairs():
    scores = torch.tensor([[0.5, 0.01]])
    det = topk_detections(scores, torch.zeros(1, 4), k=100, score_threshold=0.1)
    assert len(det) == 1


def test_detections_validate_lengths():
    with pytest.raises(ValueError):
        Detections(np.zeros((2, 4)), np.zeros(3), np.zeros(2))


def test_clip_boxes():
    det = Detections(np.array([[-5, -5, 120, 90]]), np.array([1.0]), np.array([0]))
    np.testing.assert_array_equal(clip_boxes(det, height=80, width=100).boxes, [[0, 0, 100, 80]])


def test_grounding_prompt_spans_point_to_names():
    prompt, spans = build_grounding_prompt(["Traffic Light", "bow_(weapon)", "St. Bernard"])
    names = [prompt[s:e] for s, e in spans]
    assert names == ["traffic light", "bow (weapon)", "st bernard"]
    assert prompt == "traffic light. bow (weapon). st bernard."


def test_chunk_vocabulary_respects_budget():
    lengths = [3, 5, 2, 7, 1, 4]
    budget = 12
    chunks = chunk_vocabulary(lengths, budget)
    assert sorted(i for c in chunks for i in c) == list(range(len(lengths)))
    for c in chunks:
        assert 2 + sum(lengths[i] + 1 for i in c) <= budget


def test_chunk_vocabulary_rejects_oversized_class():
    with pytest.raises(ValueError):
        chunk_vocabulary([20], max_tokens=10)
