"""Car Detector: desktop app that runs the two trained models side by side on your own photos.

HOW TO RUN: open this file in VS Code and click "Run Python File" (▶),
with the .venv interpreter selected.

Two models answer for every image, independently:
  * YOLO11s (detector)        finds the car(s), draws boxes, gives a class per box
  * ViT-B/16 (classifier)     looks at the WHOLE image (as in training) and gives its top-5
A verdict badge says whether they agree. On the Stanford Cars test set they agree on ~91 % of images.

Features
  * open an image (button) or drag & drop it anywhere on the window
  * the models run in a background thread, so the window never freezes
  * YOLO card: best answer, its brand / country / body / year, and every detection with a confidence bar
  * ViT card: top-5 classes with probability bars
  * confidence slider for YOLO boxes; the image is re-predicted when it changes
  * "Models…" lets you pick another YOLO weights file or another ViT run folder
    (a folder of outputs/vit/ containing best.pt + test_metrics.json)
  * if the ViT run is missing, the app still works with YOLO alone

Colour code (same as the result figures): YOLO = blue, ViT = orange.

Important: these are CLOSED-SET models. They only know the 195 Stanford Cars classes
(mostly 1991-2012 models). Any car they see is forced into one of these classes, so a
2024 car will still get a confident, wrong name.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
                               QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider, QVBoxLayout,
                               QWidget)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "outputs" / "train" / "yolo11s_cars" / "weights" / "best.pt"
DEFAULT_VIT_RUN = ROOT / "outputs" / "vit" / "vit_b16_384_improved"
CLASS_META_FILE = ROOT / "data" / "stanford_cars" / "annotations" / "test.json"
IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.webp)"

# ---- design tokens ------------------------------------------------------------------------
YOLO_HEX, VIT_HEX = "#257de0", "#f47230"
BG, CARD, BORDER = "#f3f4f7", "#ffffff", "#e3e5ea"
TEXT, TEXT2, TEXT3 = "#191919", "#5f6470", "#9aa0ab"
STATUS = {  # verdict badge: (background, text, icon)
    "agree": ("#e3f4e6", "#0b6b1d", "✓"),
    "brand": ("#fff3d6", "#8a5a00", "≈"),
    "close": ("#fff3d6", "#8a5a00", "≈"),
    "disagree": ("#fde4e4", "#a32020", "✗"),
    "neutral": ("#eceef2", "#5f6470", "•"),
}
FONT = "Segoe UI"

STYLE = f"""
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ font-family: '{FONT}'; font-size: 10pt; color: {TEXT}; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; }}
QFrame#header {{ background: #14171f; }}
QLabel#appTitle {{ color: white; font-size: 17pt; font-weight: 700; }}
QLabel#appSubtitle {{ color: #aab1bf; font-size: 9.5pt; }}
QLabel#cardTitle {{ font-size: 11pt; font-weight: 700; }}
QLabel#muted {{ color: {TEXT2}; }}
QLabel#faint {{ color: {TEXT3}; font-size: 9pt; }}
QLabel#answer {{ font-size: 15pt; font-weight: 700; }}
QLabel#chip {{ background: #eef0f4; color: {TEXT2}; border-radius: 9px; padding: 2px 9px; font-size: 9pt; }}
QPushButton {{ background: white; border: 1px solid {BORDER}; border-radius: 9px; padding: 7px 16px; }}
QPushButton:hover {{ background: #f7f8fa; border-color: #c9ccd4; }}
QPushButton:disabled {{ color: {TEXT3}; }}
QPushButton#primary {{ background: {YOLO_HEX}; color: white; border: none; font-weight: 600; padding: 8px 20px; }}
QPushButton#primary:hover {{ background: #1b6fd0; }}
QPushButton#primary:disabled {{ background: #a9c8ef; }}
QPushButton#ghost {{ background: transparent; color: #d6dbe5; border: 1px solid #3a4150; }}
QPushButton#ghost:hover {{ background: #232836; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {YOLO_HEX}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; border: 2px solid {YOLO_HEX}; width: 14px; height: 14px;
                              margin: -7px 0; border-radius: 9px; }}
QProgressBar {{ background: #eef0f4; border: none; border-radius: 4px; height: 8px; }}
QLineEdit {{ background: white; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 8px; }}
QScrollArea, QScrollArea > QWidget > QWidget, QWidget#rightPanel {{ border: none; background: {BG}; }}
QStatusBar {{ background: {CARD}; color: {TEXT2}; border-top: 1px solid {BORDER}; }}
"""


# ---- data / models --------------------------------------------------------------------------
def load_class_metadata() -> dict[str, dict]:
    """car name -> {make, country, body, year}. Empty dict if the file is missing."""
    if not CLASS_META_FILE.exists():
        return {}
    cats = json.loads(CLASS_META_FILE.read_text(encoding="utf-8"))["categories"]
    return {c["name"]: c for c in cats}


def read_image_bgr(path: str) -> np.ndarray:
    """cv2.imread fails on non-ASCII Windows paths; imdecode(fromfile) does not."""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return img


def load_vit(run_dir: Path):
    """Rebuild the fine-tuned ViT from outputs/vit/<run>/ (best.pt = state_dict, test_metrics.json =
    settings). Returns (predict_fn, description) or None if the run folder is incomplete."""
    if not ((run_dir / "best.pt").exists() and (run_dir / "test_metrics.json").exists()):
        return None
    os.environ["USE_HUB_KERNELS"] = "NO"   # transformers 5.x: no Hub queries on train()/eval()
    import torch
    from PIL import Image
    from torchvision import transforms as T
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

    info = json.loads((run_dir / "test_metrics.json").read_text())
    model_id, size = info["model"], info["img_size"]
    # same class order as train_vit.py: categories sorted by id
    cats = sorted(json.loads(CLASS_META_FILE.read_text(encoding="utf-8"))["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    cfg = AutoConfig.from_pretrained(model_id, id2label=dict(enumerate(names)),
                                     label2id={n: i for i, n in enumerate(names)})
    model = AutoModelForImageClassification.from_config(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    proc = AutoImageProcessor.from_pretrained(model_id)
    # identical to eval_tf in train_vit.py: squash to a square, no crop
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(proc.image_mean, proc.image_std)])
    kwargs = {"interpolate_pos_encoding": True} if cfg.model_type == "vit" and size != 224 else {}

    @torch.no_grad()
    def predict(bgr: np.ndarray, k: int = 5):
        x = tf(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(pixel_values=x, **kwargs).logits
        probs = logits.float().softmax(-1)[0]
        top = probs.topk(k)
        return [(names[i], float(p)) for p, i in zip(top.values.tolist(), top.indices.tolist())]

    predict(np.zeros((size, size, 3), np.uint8))   # warm-up
    return predict, f"ViT-B/16 · {size} px"


class Worker(QThread):
    """Runs one function off the GUI thread and reports the result or the error."""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args) -> None:
        super().__init__()
        self.fn, self.args = fn, args

    def run(self) -> None:
        try:
            self.done.emit(self.fn(*self.args))
        except Exception as e:  # shown to the user in a dialog
            self.failed.emit(f"{type(e).__name__}: {e}")


# ---- widgets ------------------------------------------------------------------------------
def card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    shadow = QGraphicsDropShadowEffect(blurRadius=24, xOffset=0, yOffset=3)
    shadow.setColor(QColor(20, 23, 31, 28))
    frame.setGraphicsEffect(shadow)
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(10)
    return frame, lay


def label(text: str = "", name: str | None = None, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


def clear(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().deleteLater()


class ScoreRow(QWidget):
    """One prediction: rank, car name, brand line, value and a bar in the model's colour."""

    def __init__(self, rank: int, name: str, sub: str, value: float, color: str, strong: bool) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(3)
        top = QHBoxLayout()
        n = label(f"{rank}.  {name}", wrap=True)
        n.setStyleSheet(f"font-weight: {700 if strong else 500};")
        v = label(f"{value:.1%}", "muted")
        top.addWidget(n, 1)
        top.addWidget(v)
        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setValue(int(1000 * value))
        bar.setTextVisible(False)
        bar.setFixedHeight(7)
        c = QColor(color)
        fill = color if strong else f"rgba({c.red()}, {c.green()}, {c.blue()}, 110)"
        bar.setStyleSheet(f"QProgressBar::chunk {{ background: {fill}; border-radius: 3px; }}")
        lay.addLayout(top)
        if sub:
            lay.addWidget(label(sub, "faint"))
        lay.addWidget(bar)


class ImageView(QLabel):
    """Shows the image scaled to the card with rounded corners; an empty state invites a drop."""

    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(520, 420)
        self._pixmap: QPixmap | None = None
        self._empty()

    def _empty(self) -> None:
        self.setText("<div style='font-size:34pt; color:#c3c8d2'>⬆</div>"
                     "<div style='font-size:13pt; font-weight:600; color:#5f6470'>Drop a car photo here</div>"
                     "<div style='color:#9aa0ab'>or click “Open image” · JPG, PNG, BMP, WEBP</div>")
        self.setStyleSheet(f"QLabel {{ border: 2px dashed #cfd3db; border-radius: 12px; background: #fafbfc; }}")

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self.setStyleSheet("QLabel { border: none; background: transparent; }")
        self._rescale()

    def resizeEvent(self, event) -> None:
        self._rescale()
        super().resizeEvent(event)

    def _rescale(self) -> None:
        if not self._pixmap:
            return
        scaled = self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        rounded = QPixmap(scaled.size())
        rounded.fill(Qt.transparent)
        p = QPainter(rounded)
        p.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(rounded.rect()), 10, 10)
        p.setClipPath(path)
        p.drawPixmap(0, 0, scaled)
        p.end()
        self.setPixmap(rounded)


class ModelsDialog(QDialog):
    def __init__(self, parent, weights: str, vit_run: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.setMinimumWidth(640)
        self.weights, self.vit = QLineEdit(weights), QLineEdit(vit_run)
        bw, bv = QPushButton("Browse…"), QPushButton("Browse…")
        bw.clicked.connect(lambda: self._pick_file(self.weights))
        bv.clicked.connect(lambda: self._pick_dir(self.vit))
        form = QFormLayout()
        for text, edit, btn in (("YOLO weights (.pt)", self.weights, bw), ("ViT run folder", self.vit, bv)):
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(btn)
            form.addRow(text, row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Load models")
        buttons.button(QDialogButtonBox.Ok).setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def _pick_file(self, edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "YOLO weights", str(ROOT / "outputs" / "train"), "PyTorch (*.pt)")
        if path:
            edit.setText(path)

    def _pick_dir(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "ViT run folder", str(ROOT / "outputs" / "vit"))
        if path:
            edit.setText(path)


# ---- main window --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Car Detector · YOLO11s vs ViT-B/16")
        self.resize(1320, 820)
        self.setAcceptDrops(True)
        self.model = None
        self.vit = None
        self.weights_path, self.vit_path = str(DEFAULT_WEIGHTS), str(DEFAULT_VIT_RUN)
        self.meta = load_class_metadata()
        self.image_path: str | None = None
        self.image_bgr: np.ndarray | None = None
        self.worker: Worker | None = None

        # header
        header = QFrame()
        header.setObjectName("header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(24, 14, 24, 14)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(label("Car Detector", "appTitle"))
        titles.addWidget(label("Recognises 195 car models (Stanford Cars) with two networks: "
                               "a YOLO11s detector and a ViT-B/16 classifier", "appSubtitle"))
        hl.addLayout(titles, 1)
        self.models_btn = QPushButton("Models…")
        self.models_btn.setObjectName("ghost")
        self.models_btn.clicked.connect(self.edit_models)
        hl.addWidget(self.models_btn)

        # left: image card
        img_card, il = card()
        top = QHBoxLayout()
        self.open_btn = QPushButton("Open image")
        self.open_btn.setObjectName("primary")
        self.open_btn.clicked.connect(self.choose_image)
        self.file_label = label("No image", "muted")
        self.file_label.setMinimumWidth(60)
        top.addWidget(self.open_btn)
        top.addSpacing(10)
        top.addWidget(self.file_label, 1)
        self.conf_label = label("YOLO min. confidence  10 %", "muted")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 95)
        self.conf_slider.setValue(10)
        self.conf_slider.setFixedWidth(170)
        self.conf_slider.valueChanged.connect(lambda v: self.conf_label.setText(f"YOLO min. confidence  {v} %"))
        self.conf_slider.sliderReleased.connect(self.predict)
        top.addWidget(self.conf_label)
        top.addWidget(self.conf_slider)
        self.view = ImageView()
        il.addLayout(top)
        il.addWidget(self.view, 1)
        il.addWidget(label("Closed-set models: they only know 195 car models, mostly from 1991–2012. "
                           "A newer car still gets one of these names, and that name will be wrong.", "faint", True))

        # right: verdict + model cards
        self.verdict_card, vl = card()
        self.verdict_badge = label()
        self.verdict_badge.setAlignment(Qt.AlignCenter)
        self.verdict_text = label("Open an image to compare the two models.", "muted", True)
        vl.addWidget(label("Verdict", "cardTitle"))
        vl.addWidget(self.verdict_badge)
        vl.addWidget(self.verdict_text)
        self._set_badge("neutral", "Waiting for an image")

        self.yolo_card, self.yolo_body = self._model_card("YOLO11s", "detector · finds the car, then names it", YOLO_HEX)
        self.vit_card, self.vit_body = self._model_card("ViT-B/16", "classifier · names the whole image", VIT_HEX)

        right = QWidget()
        right.setObjectName("rightPanel")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(14)
        rl.addWidget(self.verdict_card)
        rl.addWidget(self.yolo_card)
        rl.addWidget(self.vit_card)
        rl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(right)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(440)
        scroll.setMaximumWidth(520)

        body = QHBoxLayout()
        body.setContentsMargins(20, 18, 20, 18)
        body.setSpacing(18)
        body.addWidget(img_card, 1)
        body.addWidget(scroll)

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        layout.addLayout(body, 1)
        self.setCentralWidget(root)
        self.status = self.statusBar()
        self._placeholder(self.yolo_body)
        self._placeholder(self.vit_body)
        self.load_model()

    # ------------------------------------------------------------------------ building blocks
    def _model_card(self, title: str, subtitle: str, color: str):
        frame, lay = card()
        head = QHBoxLayout()
        dot = QLabel()
        dot.setFixedSize(12, 12)
        dot.setStyleSheet(f"background: {color}; border-radius: 6px;")
        head.addWidget(dot)
        head.addWidget(label(title, "cardTitle"))
        head.addStretch(1)
        lay.addLayout(head)
        lay.addWidget(label(subtitle, "faint", True))
        body = QVBoxLayout()
        body.setSpacing(8)
        lay.addLayout(body)
        frame.setStyleSheet(f"QFrame#card {{ border-left: 4px solid {color}; }}")
        return frame, body

    def _placeholder(self, body, text: str = "No prediction yet") -> None:
        clear(body)
        body.addWidget(label(text, "faint"))

    def _set_badge(self, kind: str, text: str) -> None:
        bg, fg, icon = STATUS[kind]
        self.verdict_badge.setText(f"{icon}  {text}")
        self.verdict_badge.setStyleSheet(f"background: {bg}; color: {fg}; border-radius: 10px; padding: 10px; "
                                         f"font-size: 12.5pt; font-weight: 700;")

    def _chips(self, name: str) -> QWidget:
        m = self.meta.get(name, {})
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for v in (m.get("make"), m.get("country"), m.get("body_coarse"), m.get("year")):
            if v:
                row.addWidget(label(str(v), "chip"))
        row.addStretch(1)
        return w

    # ------------------------------------------------------------------------ models
    def edit_models(self) -> None:
        dlg = ModelsDialog(self, self.weights_path, self.vit_path)
        if dlg.exec():
            self.weights_path, self.vit_path = dlg.weights.text(), dlg.vit.text()
            self.load_model()

    def load_model(self) -> None:
        if self.worker and self.worker.isRunning():
            return
        path = Path(self.weights_path)
        if not path.exists():
            self.status.showMessage(f"YOLO weights not found: {path}  (train the model first)")
            return
        self.status.showMessage("Loading models…")
        self.open_btn.setEnabled(False)

        def _load(p: str, vit_dir: str):
            import torch
            from ultralytics import YOLO
            m = YOLO(p)
            m.predict(np.zeros((640, 640, 3), np.uint8), verbose=False)  # warm-up (CUDA init)
            vit = load_vit(Path(vit_dir))
            return m, vit, (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

        self._start(_load, self._on_model_loaded, str(path), self.vit_path)

    def _on_model_loaded(self, result) -> None:
        self.model, vit, device = result
        self.vit, vit_desc = vit if vit else (None, "ViT not found (YOLO only)")
        self.open_btn.setEnabled(True)
        if not self.vit:
            self._placeholder(self.vit_body, "No ViT run found. Choose one with “Models…”.")
        self.status.showMessage(f"Ready  ·  YOLO11s · {len(self.model.names)} classes  ·  {vit_desc}  ·  {device}")
        if self.image_bgr is not None:
            self.predict()

    # ------------------------------------------------------------------------ image
    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open image", str(Path.home() / "Pictures"), IMAGE_FILTER)
        if path:
            self.open_image(path)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls:
            self.open_image(urls[0].toLocalFile())

    def open_image(self, path: str) -> None:
        try:
            self.image_bgr = read_image_bgr(path)
        except IOError as e:
            QMessageBox.warning(self, "Cannot open image", str(e))
            return
        self.image_path = path
        h, w = self.image_bgr.shape[:2]
        self.file_label.setText(f"{Path(path).name}  ·  {w}×{h}")
        self.view.set_pixmap(self._to_pixmap(self.image_bgr))
        self.predict()

    # ------------------------------------------------------------------------ prediction
    def predict(self) -> None:
        if self.model is None or self.image_bgr is None or (self.worker and self.worker.isRunning()):
            return
        conf = self.conf_slider.value() / 100
        self.status.showMessage("Predicting…")
        self._set_badge("neutral", "Analysing…")

        def _predict(model, vit, img, c):
            t0 = time.perf_counter()
            r = model.predict(img, conf=c, imgsz=640, max_det=20, verbose=False)[0]
            ms = 1000 * (time.perf_counter() - t0)
            b = r.boxes
            t1 = time.perf_counter()
            vit_top = vit(img) if vit else []
            vit_ms = 1000 * (time.perf_counter() - t1)
            return (b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), ms,
                    vit_top, vit_ms)

        self._start(_predict, self._on_predicted, self.model, self.vit, self.image_bgr, conf)

    def _on_predicted(self, result) -> None:
        boxes, scores, classes, ms, vit_top, vit_ms = result
        order = np.argsort(-scores)
        names = self.model.names

        # YOLO card
        clear(self.yolo_body)
        if len(order):
            best = names[int(classes[order[0]])]
            self.yolo_body.addWidget(label(best, "answer", True))
            self.yolo_body.addWidget(self._chips(best))
            self.yolo_body.addWidget(label(f"{len(order)} detection(s) above {self.conf_slider.value()} %  ·  "
                                           f"{ms:.0f} ms", "faint"))
            for rank, i in enumerate(order[:5]):
                name = names[int(classes[i])]
                self.yolo_body.addWidget(ScoreRow(rank + 1, name, "", float(scores[i]), YOLO_HEX, rank == 0))
        else:
            self._placeholder(self.yolo_body, "No car detected above the confidence threshold. "
                                              "Try lowering the slider.")

        # ViT card
        if vit_top:
            clear(self.vit_body)
            self.vit_body.addWidget(label(vit_top[0][0], "answer", True))
            self.vit_body.addWidget(self._chips(vit_top[0][0]))
            self.vit_body.addWidget(label(f"top-5 over 195 classes  ·  {vit_ms:.0f} ms", "faint"))
            for rank, (name, p) in enumerate(vit_top):
                self.vit_body.addWidget(ScoreRow(rank + 1, name, "", p, VIT_HEX, rank == 0))

        # verdict
        yolo_name = names[int(classes[order[0]])] if len(order) else None
        vit_name = vit_top[0][0] if vit_top else None
        if not vit_top:
            kind, text, detail = "neutral", "YOLO only", "Load a ViT run to compare the two models."
        elif yolo_name is None:
            kind, text, detail = "neutral", "Only the ViT answers", "YOLO found no car above the threshold."
        elif yolo_name == vit_name:
            kind, text, detail = "agree", "Both models agree", yolo_name
        elif self.meta.get(yolo_name, {}).get("make") == self.meta.get(vit_name, {}).get("make"):
            kind, text, detail = ("brand", "Same brand, different model",
                                  f"Both say {self.meta[yolo_name]['make']}, but not the same model.")
        elif yolo_name in [n for n, _ in vit_top]:
            kind, text, detail = "close", "Partial agreement", "YOLO's answer is in the ViT's top-5."
        else:
            kind, text, detail = "disagree", "The models disagree", "Different brands: treat both answers with care."
        self._set_badge(kind, text)
        self.verdict_text.setText(detail)

        self.view.set_pixmap(self._draw(boxes[order], scores[order], classes[order]))
        timing = f"YOLO {ms:.0f} ms" + (f" · ViT {vit_ms:.0f} ms" if vit_top else "")
        self.status.showMessage(f"{len(order)} detection(s)  ·  {timing}  ·  {Path(self.image_path).name}")

    # ------------------------------------------------------------------------ helpers
    def _start(self, fn, on_done, *args) -> None:
        self.worker = Worker(fn, *args)
        self.worker.done.connect(on_done)
        self.worker.failed.connect(self._on_error)
        self.worker.start()

    def _on_error(self, message: str) -> None:
        self.open_btn.setEnabled(self.model is not None)
        self.status.showMessage("Error")
        QMessageBox.critical(self, "Error", message)

    @staticmethod
    def _to_pixmap(bgr: np.ndarray) -> QPixmap:
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w, _ = rgb.shape
        return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())

    def _draw(self, boxes, scores, classes) -> QPixmap:
        pix = self._to_pixmap(self.image_bgr)
        # draw on an upscaled copy of small images, so boxes and text stay sharp on screen
        scale = max(1.0, 1200 / max(pix.width(), pix.height()))
        if scale > 1:
            pix = pix.scaled(int(pix.width() * scale), int(pix.height() * scale),
                             Qt.KeepAspectRatio, Qt.SmoothTransformation)
            boxes = boxes * scale
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        short = min(pix.width(), pix.height())
        thick = max(2, int(short / 180))
        blue = QColor(YOLO_HEX)
        for rank in reversed(range(len(boxes))):  # draw the best box last, on top
            x0, y0, x1, y1 = boxes[rank]
            if rank:
                pen = QPen(QColor(255, 255, 255, 200), max(1, thick // 2), Qt.DashLine)
            else:
                pen = QPen(blue, thick)
            p.setPen(pen)
            p.drawRoundedRect(QRectF(x0, y0, x1 - x0, y1 - y0), thick * 2, thick * 2)
            if rank == 0:
                text = f"{self.model.names[int(classes[rank])]}  {scores[rank]:.0%}"
                # largest font (in image pixels) whose label still fits inside the image
                size = max(6, short // 22)
                while True:
                    p.setFont(QFont(FONT, -1, QFont.Bold))
                    f = p.font()
                    f.setPixelSize(size)
                    p.setFont(f)
                    pad = max(3, size // 3)
                    rect = p.fontMetrics().boundingRect(text).adjusted(-pad, -pad // 2, pad, pad // 2)
                    if rect.width() <= 0.96 * pix.width() or size <= 6:
                        break
                    size -= 1
                x = min(max(0, int(x0)), pix.width() - rect.width())
                y = int(y0) - rect.height() - thick
                if y < 0:   # no room above the box: put the label inside its top edge
                    y = int(y0) + thick
                rect.moveTopLeft(QRectF(x, y, 0, 0).topLeft().toPoint())
                path = QPainterPath()
                path.addRoundedRect(QRectF(rect), 6, 6)
                p.fillPath(path, blue)
                p.setPen(QColor("white"))
                p.drawText(rect, Qt.AlignCenter, text)
        p.end()
        return pix


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
