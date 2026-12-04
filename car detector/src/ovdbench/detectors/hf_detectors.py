"""Hugging Face `transformers` wrappers: OWLv2 and Grounding DINO.

Why `transformers` instead of the official repositories?
  * The official Grounding DINO repo compiles a custom CUDA kernel (multi-scale
    deformable attention). On Windows + Blackwell (sm_120) this is fragile. The HF port
    implements the same operator in pure PyTorch (grid_sample) — slower, but portable.
  * One dependency, Apache-2.0 licensed, versioned weights on the Hub.
Cost: latency numbers are those of the HF implementation, not of the authors' kernels.
This must be stated in the report.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch

from .base import Detections, Detector, DetectorConfig
from .postprocess import clip_boxes, cxcywh_to_xyxy, topk_detections

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# OWLv2
# --------------------------------------------------------------------------------------
class Owlv2Detector(Detector):
    """OWLv2 (Minderer et al., NeurIPS 2023).

    Each ViT output token predicts one box and a class embedding; the class score is a
    sigmoid of the (scaled, shifted) cosine similarity with each text embedding.
    Text embeddings do not depend on the image, so they are computed ONCE per
    vocabulary and cached: per-image cost is independent of the vocabulary size apart
    from a Q×C matrix product. This is an architectural advantage over Grounding DINO,
    whose text and image features are fused.

    extra options:
      prompt_templates: list[str] with "{}" placeholder. Several templates = prompt
                        ensemble (mean of L2-normalised embeddings, as in CLIP).
      use_objectness:   multiply class scores by the objectness head's sigmoid.
    """

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.processor = Owlv2Processor.from_pretrained(cfg.weights)
        self.model = (
            Owlv2ForObjectDetection.from_pretrained(cfg.weights, dtype=self.torch_dtype)
            .to(self.device)
            .eval()
        )
        self.templates: list[str] = list(cfg.extra.get("prompt_templates", ["a photo of a {}"]))
        self.use_objectness: bool = bool(cfg.extra.get("use_objectness", False))
        self._cache_key: tuple | None = None
        self._query_embeds: torch.Tensor | None = None

    @torch.inference_mode()
    def encode_vocabulary(self, vocabulary: Sequence[str]) -> torch.Tensor:
        """Return (C, D) class embeddings, cached per (vocabulary, templates)."""
        key = (tuple(vocabulary), tuple(self.templates))
        if key == self._cache_key and self._query_embeds is not None:
            return self._query_embeds

        per_template = []
        for template in self.templates:
            prompts = [template.format(c) for c in vocabulary]
            chunks = []
            for i in range(0, len(prompts), 256):  # bound memory for LVIS-size vocabularies
                tok = self.processor(text=prompts[i : i + 256], return_tensors="pt")
                out = self.model.owlv2.get_text_features(
                    input_ids=tok["input_ids"].to(self.device),
                    attention_mask=tok["attention_mask"].to(self.device),
                )
                emb = out if torch.is_tensor(out) else out.pooler_output
                chunks.append(emb)
            emb = torch.cat(chunks)
            per_template.append(emb / emb.norm(dim=-1, keepdim=True))
        query = torch.stack(per_template).mean(0)

        self._cache_key, self._query_embeds = key, query
        return query

    @torch.inference_mode()
    def predict(self, image: np.ndarray, vocabulary: Sequence[str]) -> Detections:
        self.check_image(image)
        h, w = image.shape[:2]
        query = self.encode_vocabulary(vocabulary)

        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.to(self.device, self.torch_dtype)

        feature_map, _ = self.model.image_embedder(pixel_values=pixel_values)
        b, gh, gw, d = feature_map.shape
        image_feats = feature_map.reshape(b, gh * gw, d)
        query_mask = torch.ones(1, query.shape[0], dtype=torch.bool, device=self.device)
        logits, _ = self.model.class_predictor(image_feats, query[None].to(image_feats.dtype), query_mask)
        boxes = self.model.box_predictor(image_feats, feature_map)  # cxcywh in [0,1] of padded square

        scores = logits[0].float().sigmoid()  # (Q, C)
        if self.use_objectness:
            scores = scores * self.model.objectness_predictor(image_feats)[0].float().sigmoid()[:, None]

        # OWLv2 pads the image to a square (bottom/right) before resizing, so normalised
        # coordinates refer to a max(h, w) square, NOT to (w, h). Classic source of bugs.
        side = float(max(h, w))
        boxes_xyxy = cxcywh_to_xyxy(boxes[0].float()) * side

        det = topk_detections(scores, boxes_xyxy, self.cfg.max_detections, self.cfg.score_threshold)
        return clip_boxes(det, h, w)


# --------------------------------------------------------------------------------------
# Grounding DINO
# --------------------------------------------------------------------------------------
def build_grounding_prompt(class_names: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """Build "cls1. cls2. cls3." and return the character span of every class name.

    Grounding DINO's text encoder masks attention between phrases separated by '.'
    (sub-sentence representation), so each class is encoded independently of the
    others. Names are lower-cased (the model was trained on lower-case prompts) and
    any '.' inside a name is removed because it would act as a separator.
    """
    parts, spans, pos = [], [], 0
    for name in class_names:
        clean = " ".join(name.replace(".", " ").replace("_", " ").lower().split())
        if not clean:
            raise ValueError(f"Empty class name after cleaning: {name!r}")
        spans.append((pos, pos + len(clean)))
        parts.append(clean + ".")
        pos += len(clean) + 2  # ". " separator
    return " ".join(parts), spans


def chunk_vocabulary(token_lengths: Sequence[int], max_tokens: int) -> list[list[int]]:
    """Greedily split class indices into chunks whose prompt fits in `max_tokens`.

    Cost of a chunk = 2 ([CLS], [SEP]) + Σ (tokens(name) + 1 for the '.').
    BERT's WordPiece splits on whitespace and punctuation first, so token counts of
    individual names add up exactly to the count of the joined prompt.
    """
    chunks: list[list[int]] = []
    current: list[int] = []
    used = 2
    for idx, n in enumerate(token_lengths):
        cost = n + 1
        if cost + 2 > max_tokens:
            raise ValueError(f"Class {idx} alone needs {cost + 2} tokens > {max_tokens}")
        if used + cost > max_tokens:
            chunks.append(current)
            current, used = [], 2
        current.append(idx)
        used += cost
    if current:
        chunks.append(current)
    return chunks


class GroundingDinoDetector(Detector):
    """Grounding DINO (Liu et al., ECCV 2024), HF implementation.

    Classification is phrase grounding: the decoder outputs, for each of the 900
    queries, a sigmoid score against each TEXT TOKEN. A class score is obtained by
    averaging the token probabilities over the tokens of that class name (the
    "positive map" used by the official COCO evaluation).

    The text encoder accepts at most `max_text_len` (=256) tokens, so large
    vocabularies are split into chunks and the IMAGE IS RE-ENCODED FOR EVERY CHUNK
    (text and image are fused early, nothing can be cached). Latency grows linearly
    with vocabulary size — this is measured, not hidden.
    """

    def __init__(self, cfg: DetectorConfig) -> None:
        super().__init__(cfg)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(cfg.weights)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(cfg.weights, dtype=self.torch_dtype)
            .to(self.device)
            .eval()
        )
        self.tokenizer = self.processor.tokenizer
        self.max_text_len: int = int(cfg.extra.get("max_text_len", self.model.config.max_text_len))
        self._chunk_cache: tuple[tuple, list] | None = None

    def _prepare_chunks(self, vocabulary: Sequence[str]) -> list[dict]:
        key = tuple(vocabulary)
        if self._chunk_cache and self._chunk_cache[0] == key:
            return self._chunk_cache[1]

        names = [build_grounding_prompt([c])[0][:-1] for c in vocabulary]  # cleaned names
        lengths = [len(self.tokenizer(n, add_special_tokens=False)["input_ids"]) for n in names]
        chunks = []
        for idx in chunk_vocabulary(lengths, self.max_text_len):
            prompt, spans = build_grounding_prompt([vocabulary[i] for i in idx])
            enc = self.tokenizer(prompt, return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            if len(offsets) > self.max_text_len:
                raise RuntimeError("Token budget exceeded; chunking assumption violated")
            pos_map = torch.zeros(len(idx), self.max_text_len)
            for row, (s, e) in enumerate(spans):
                for t, (ts, te) in enumerate(offsets):
                    if te > ts and ts >= s and te <= e:  # token inside the class span
                        pos_map[row, t] = 1.0
            if (pos_map.sum(1) == 0).any():
                raise RuntimeError("A class name was mapped to zero tokens")
            pos_map = pos_map / pos_map.sum(1, keepdim=True)  # mean over class tokens
            chunks.append({"prompt": prompt, "class_idx": torch.tensor(idx), "pos_map": pos_map.to(self.device)})

        self._chunk_cache = (key, chunks)
        log.debug("Grounding DINO: %d classes -> %d prompt chunk(s)", len(vocabulary), len(chunks))
        return chunks

    @torch.inference_mode()
    def predict(self, image: np.ndarray, vocabulary: Sequence[str]) -> Detections:
        self.check_image(image)
        h, w = image.shape[:2]
        scale = torch.tensor([w, h, w, h], device=self.device, dtype=torch.float32)

        partial = []
        for chunk in self._prepare_chunks(vocabulary):
            inputs = self.processor(images=image, text=chunk["prompt"], return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.torch_dtype)
            out = self.model(**inputs)

            token_probs = out.logits[0].float().sigmoid()  # (900, max_text_len); padded tokens -> 0
            token_probs = torch.nan_to_num(token_probs, nan=0.0)
            scores = token_probs @ chunk["pos_map"].T  # (900, C_chunk)
            boxes = cxcywh_to_xyxy(out.pred_boxes[0].float()) * scale

            det = topk_detections(scores, boxes, self.cfg.max_detections, self.cfg.score_threshold)
            det.labels = chunk["class_idx"].numpy()[det.labels]
            partial.append(det)

        merged = Detections(
            np.concatenate([d.boxes for d in partial]),
            np.concatenate([d.scores for d in partial]),
            np.concatenate([d.labels for d in partial]),
        ).sorted()
        merged = merged.filter(np.arange(len(merged)) < self.cfg.max_detections)
        return clip_boxes(merged, h, w)
