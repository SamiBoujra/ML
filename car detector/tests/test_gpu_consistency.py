"""GPU tests: our optimised wrappers must match the reference HF implementations.

Run with:  pytest -m gpu
"""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.gpu
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@needs_cuda
def test_owlv2_cached_text_path_matches_reference_forward():
    """Our cached-vocabulary OWLv2 path must reproduce model.forward() + the official
    post-processing (scores and boxes) to numerical precision."""
    from ovdbench.detectors import DetectorConfig, build_detector

    det = build_detector(DetectorConfig(name="owlv2", weights="google/owlv2-base-patch16-ensemble",
                                        extra={"family": "owlv2"}))
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(300, 500, 3), dtype=np.uint8)
    vocab = ["cat", "dog", "remote control"]

    ours = det.predict(image, vocab)

    proc, model = det.processor, det.model
    inputs = proc(text=[[f"a photo of a {c}" for c in vocab]], images=image, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model(**inputs)
    ref_scores = out.logits[0].sigmoid()
    ours_q = torch.tensor(ours.scores[:5])
    ref_top = ref_scores.flatten().topk(5).values.cpu()
    torch.testing.assert_close(ours_q, ref_top, atol=1e-4, rtol=1e-4)

    ref = proc.image_processor.post_process_object_detection(out, threshold=0.0, target_sizes=[(300, 500)])[0]
    best_ref_box = ref["boxes"][ref["scores"].argmax()].cpu().numpy()
    np.testing.assert_allclose(np.clip(best_ref_box, [0, 0, 0, 0], [500, 300, 500, 300]),
                               ours.boxes[0], atol=1e-2)
