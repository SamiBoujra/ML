"""Region-of-interest extraction for the sequential hybrid (Phase 2, architecture C).

Boxes are (x1, y1, x2, y2) in pixels of the original image. Grey (128, 128, 128) is the fill colour:
after the ViT normalisation (mean 0.5, std 0.5) it becomes exactly 0.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

GREY = (128, 128, 128)


def expand(box, margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Enlarge by margin * w on the left and right and margin * h on top and bottom, clip to the image."""
    x1, y1, x2, y2 = box
    mx, my = margin * (x2 - x1), margin * (y2 - y1)
    return (max(0, int(round(x1 - mx))), max(0, int(round(y1 - my))),
            min(width, int(round(x2 + mx))), min(height, int(round(y2 + my))))


def letterbox(img: Image.Image, size: int) -> Image.Image:
    """Resize so that the long side is `size` (aspect ratio kept), centre on a grey square."""
    s = size / max(img.width, img.height)
    w, h = max(1, round(img.width * s)), max(1, round(img.height * s))
    canvas = Image.new("RGB", (size, size), GREY)
    canvas.paste(img.resize((w, h), Image.Resampling.BILINEAR), ((size - w) // 2, (size - h) // 2))
    return canvas


def mask_outside(img: Image.Image, box) -> Image.Image:
    """Keep the whole frame but replace the pixels outside `box` by grey."""
    out = Image.new("RGB", img.size, GREY)
    out.paste(img.crop(box), box[:2])
    return out


def make_roi(img: Image.Image, box, mode: str, margin: float, size: int) -> Image.Image:
    """mode: 'crop' (squash-resized later by the ViT transform), 'letterbox' (returns size x size),
    'mask' (full frame, outside of the box greyed). box None -> the full image is returned unchanged."""
    if box is None or not np.all(np.isfinite(box)):
        return img
    b = expand(box, margin, img.width, img.height)
    if b[2] - b[0] < 2 or b[3] - b[1] < 2:
        return img
    if mode == "crop":
        return img.crop(b)
    if mode == "letterbox":
        return letterbox(img.crop(b), size)
    if mode == "mask":
        return mask_outside(img, b)
    raise ValueError(mode)
