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
  * YOLO panel: best answer, its brand / country / body / year, and every detection with a confidence bar
  * ViT panel: top-5 classes with probability bars
  * confidence slider for YOLO boxes; the image is re-predicted when it changes
  * "Models..." lets you pick another YOLO weights file or another ViT run folder
    (a folder of outputs/vit/ containing best.pt + test_metrics.json)
  * if the ViT run is missing, the app still works with YOLO alone

Colour code (same as the result figures): YOLO = blue, ViT = teal.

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
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider, QVBoxLayout,
                               QWidget)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "outputs" / "train" / "yolo11s_cars" / "weights" / "best.pt"
DEFAULT_VIT_RUN = ROOT / "outputs" / "vit" / "vit_b16_384_improved"
CLASS_META_FILE = ROOT / "data" / "stanford_cars" / "annotations" / "test.json"
IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.webp)"

# design tokens (dark, technical)
YOLO_HEX, VIT_HEX = "#338ced", "#00a888"
BG, PANEL, LINE = "#111316", "#171a1e", "#2a2f35"
TEXT, TEXT2, TEXT3 = "#e4e6e9", "#9aa1ab", "#636a73"
STATUS = {  # verdict: (colour, label)
    "agree": ("#3fb950", "MATCH"),
    "brand": ("#d29922", "SAME BRAND"),
    "close": ("#d29922", "PARTIAL"),
    "disagree": ("#f85149", "MISMATCH"),
    "neutral": ("#636a73", "IDLE"),
}
FONT, MONO = "Segoe UI", "Consolas"

STYLE = f"""
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ font-family: '{FONT}'; font-size: 10pt; color: {TEXT}; background: transparent; }}
QWidget#root {{ background: {BG}; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {LINE}; }}
QFrame#topbar {{ background: {BG}; border-bottom: 1px solid {LINE}; }}
QFrame#rule {{ background: {LINE}; max-height: 1px; min-height: 1px; }}
QLabel#appTitle {{ font-family: '{MONO}'; font-size: 13pt; font-weight: 700; letter-spacing: 3px; }}
QLabel#appSubtitle {{ color: {TEXT3}; font-family: '{MONO}'; font-size: 9pt; }}
QLabel#section {{ color: {TEXT2}; font-family: '{MONO}'; font-size: 8.5pt; letter-spacing: 2px; }}
QLabel#muted {{ color: {TEXT2}; }}
QLabel#faint {{ color: {TEXT3}; font-size: 9pt; }}
QLabel#mono {{ color: {TEXT2}; font-family: '{MONO}'; font-size: 9.5pt; }}
QLabel#answer {{ font-size: 14pt; font-weight: 600; }}
QLabel#tags {{ color: {TEXT2}; font-family: '{MONO}'; font-size: 9pt; }}
QPushButton {{ background: {PANEL}; border: 1px solid {LINE}; padding: 6px 14px; font-family: '{MONO}';
              font-size: 9pt; letter-spacing: 1px; color: {TEXT}; }}
QPushButton:hover {{ border-color: {TEXT3}; }}
QPushButton:disabled {{ color: {TEXT3}; }}
QPushButton#primary {{ border-color: {YOLO_HEX}; color: {YOLO_HEX}; }}
QPushButton#primary:hover {{ background: #1b2a3b; }}
QSlider::groove:horizontal {{ height: 2px; background: {LINE}; }}
QSlider::sub-page:horizontal {{ background: {YOLO_HEX}; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 4px; margin: -8px 0; }}
QProgressBar {{ background: {LINE}; border: none; }}
QLineEdit {{ background: {BG}; border: 1px solid {LINE}; padding: 5px 7px; font-family: '{MONO}'; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ border: none; background: {BG}; }}
QScrollBar:vertical {{ background: {BG}; width: 8px; }}
QScrollBar::handle:vertical {{ background: {LINE}; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QStatusBar {{ background: {BG}; color: {TEXT3}; border-top: 1px solid {LINE}; font-family: '{MONO}'; font-size: 9pt; }}
QDialogButtonBox QPushButton {{ min-width: 90px; }}
"""


# data / models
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
    return predict, f"ViT-B/16 | {size} px"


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


# widgets
def card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("panel")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(14, 12, 14, 14)
    lay.setSpacing(8)
    return frame, lay


def rule() -> QFrame:
    line = QFrame()
    line.setObjectName("rule")
    return line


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
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(2)
        top = QHBoxLayout()
        r = label(f"{rank:02d}", "mono")
        r.setFixedWidth(24)
        n = label(name, wrap=True)
        n.setStyleSheet(f"color: {TEXT if strong else TEXT2}; font-weight: {600 if strong else 400};")
        v = label(f"{value:6.3f}", "mono")
        if strong:
            v.setStyleSheet(f"color: {color};")
        top.addWidget(r)
        top.addWidget(n, 1)
        top.addWidget(v)
        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setValue(int(1000 * value))
        bar.setTextVisible(False)
        bar.setFixedHeight(3)
        c = QColor(color)
        fill = color if strong else f"rgba({c.red()}, {c.green()}, {c.blue()}, 90)"
        bar.setStyleSheet(f"QProgressBar::chunk {{ background: {fill}; }}")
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
        self.setText(f"<div style='font-family:{MONO}; font-size:11pt; color:{TEXT2}; letter-spacing:2px'>"
                     f"NO IMAGE</div><div style='color:{TEXT3}'>drop a photo here or press OPEN</div>")
        self.setStyleSheet(f"QLabel {{ border: 1px solid {LINE}; background: #0b0c0e; }}")

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self.setStyleSheet(f"QLabel {{ border: 1px solid {LINE}; background: #0b0c0e; }}")
        self._rescale()

    def resizeEvent(self, event) -> None:
        self._rescale()
        super().resizeEvent(event)

    def _rescale(self) -> None:
        if not self._pixmap:
            return
        self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class ModelsDialog(QDialog):
    def __init__(self, parent, weights: str, vit_run: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.setMinimumWidth(640)
        self.weights, self.vit = QLineEdit(weights), QLineEdit(vit_run)
        bw, bv = QPushButton("Browse..."), QPushButton("Browse...")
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


# main window
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Car Detector | YOLO11s vs ViT-B/16")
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
        header.setObjectName("topbar")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(18, 10, 18, 10)
        hl.addWidget(label("CAR DETECTOR", "appTitle"))
        hl.addSpacing(18)
        hl.addWidget(label("stanford cars / 195 classes / yolo11s + vit-b16", "appSubtitle"), 1)
        self.models_btn = QPushButton("MODELS")
        self.models_btn.clicked.connect(self.edit_models)
        hl.addWidget(self.models_btn)

        # left: image card
        img_card, il = card()
        top = QHBoxLayout()
        self.open_btn = QPushButton("OPEN")
        self.open_btn.setObjectName("primary")
        self.open_btn.clicked.connect(self.choose_image)
        self.file_label = label("-", "mono")
        self.file_label.setMinimumWidth(60)
        top.addWidget(self.open_btn)
        top.addSpacing(10)
        top.addWidget(self.file_label, 1)
        self.conf_label = label("CONF >= 0.10", "mono")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 95)
        self.conf_slider.setValue(10)
        self.conf_slider.setFixedWidth(170)
        self.conf_slider.valueChanged.connect(lambda v: self.conf_label.setText(f"CONF >= {v / 100:.2f}"))
        self.conf_slider.sliderReleased.connect(self.predict)
        top.addWidget(self.conf_label)
        top.addWidget(self.conf_slider)
        self.view = ImageView()
        il.addLayout(top)
        il.addWidget(self.view, 1)
        il.addWidget(label("closed-set: 195 known models (1991-2012). A newer car still gets one of these "
                           "names, and it will be wrong.", "faint", True))

        # right: verdict + model cards
        self.verdict_card, vl = card()
        self.verdict_badge = label()
        self.verdict_badge.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.verdict_text = label("Open an image to compare the two models.", "muted", True)
        vl.addWidget(label("VERDICT", "section"))
        vl.addWidget(self.verdict_badge)
        vl.addWidget(self.verdict_text)
        self._set_badge("neutral", "waiting for an image")

        self.yolo_card, self.yolo_body = self._model_card("YOLO11S", "DETECTOR", YOLO_HEX)
        self.vit_card, self.vit_body = self._model_card("VIT-B/16", "CLASSIFIER", VIT_HEX)

        right = QWidget()
        right.setObjectName("rightPanel")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(10)
        rl.addWidget(self.verdict_card)
        rl.addWidget(self.yolo_card)
        rl.addWidget(self.vit_card)
        rl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(right)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(420)
        scroll.setMaximumWidth(480)

        body = QHBoxLayout()
        body.setContentsMargins(12, 12, 12, 12)
        body.setSpacing(10)
        body.addWidget(img_card, 1)
        body.addWidget(scroll)

        root = QWidget()
        root.setObjectName("root")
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

    # building blocks
    def _model_card(self, title: str, subtitle: str, color: str):
        frame, lay = card()
        head = QHBoxLayout()
        mark = QLabel()
        mark.setFixedSize(3, 14)
        mark.setStyleSheet(f"background: {color};")
        head.addWidget(mark)
        t = label(f"{title}  /  {subtitle}", "section")
        head.addWidget(t, 1)
        self_time = label("", "mono")
        head.addWidget(self_time)
        lay.addLayout(head)
        lay.addWidget(rule())
        body = QVBoxLayout()
        body.setSpacing(6)
        lay.addLayout(body)
        return frame, body

    def _placeholder(self, body, text: str = "No prediction yet") -> None:
        clear(body)
        body.addWidget(label(text, "faint"))

    def _set_badge(self, kind: str, text: str) -> None:
        color, word = STATUS[kind]
        self.verdict_badge.setText(f"<span style='font-family:{MONO}; font-size:20pt; font-weight:700; "
                                   f"letter-spacing:3px; color:{color}'>{word}</span>"
                                   f"<span style='color:{TEXT2}; font-size:10pt'>&nbsp;&nbsp;{text}</span>")
        self.verdict_badge.setStyleSheet("padding: 2px 0;")

    def _chips(self, name: str) -> QWidget:
        m = self.meta.get(name, {})
        parts = [str(v) for v in (m.get("make"), m.get("country"), m.get("body_coarse"), m.get("year")) if v]
        return label("  /  ".join(parts).upper(), "tags")

    # models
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
        self.status.showMessage("Loading models...")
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
            self._placeholder(self.vit_body, "No ViT run found. Choose one with “Models...”.")
        self.status.showMessage(f"Ready  |  YOLO11s | {len(self.model.names)} classes  |  {vit_desc}  |  {device}")
        if self.image_bgr is not None:
            self.predict()

    # image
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
        self.file_label.setText(f"{Path(path).name}  |  {w}x{h}")
        self.view.set_pixmap(self._to_pixmap(self.image_bgr))
        self.predict()

    # prediction
    def predict(self) -> None:
        if self.model is None or self.image_bgr is None or (self.worker and self.worker.isRunning()):
            return
        conf = self.conf_slider.value() / 100
        self.status.showMessage("Predicting...")
        self._set_badge("neutral", "running...")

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
            self.yolo_body.addWidget(label(f"det {len(order)}   conf>={self.conf_slider.value() / 100:.2f}   "
                                           f"t {ms:.0f} ms", "mono"))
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
            self.vit_body.addWidget(label(f"top-5 / 195 classes   t {vit_ms:.0f} ms", "mono"))
            for rank, (name, p) in enumerate(vit_top):
                self.vit_body.addWidget(ScoreRow(rank + 1, name, "", p, VIT_HEX, rank == 0))

        # verdict
        yolo_name = names[int(classes[order[0]])] if len(order) else None
        vit_name = vit_top[0][0] if vit_top else None
        if not vit_top:
            kind, text, detail = "neutral", "yolo only", "Load a ViT run to compare the two models."
        elif yolo_name is None:
            kind, text, detail = "neutral", "only the vit answers", "YOLO found no car above the threshold."
        elif yolo_name == vit_name:
            kind, text, detail = "agree", "both models agree", yolo_name
        elif self.meta.get(yolo_name, {}).get("make") == self.meta.get(vit_name, {}).get("make"):
            kind, text, detail = ("brand", "different model, same brand",
                                  f"Both say {self.meta[yolo_name]['make']}, but not the same model.")
        elif yolo_name in [n for n, _ in vit_top]:
            kind, text, detail = "close", "yolo answer in vit top-5", "YOLO's answer is in the ViT's top-5."
        else:
            kind, text, detail = ("disagree", "different brands",
                                  f"{self.meta.get(yolo_name, {}).get('make', '?')} (yolo)  vs  "
                                  f"{self.meta.get(vit_name, {}).get('make', '?')} (vit)")
        self._set_badge(kind, text)
        self.verdict_text.setText(detail)

        self.view.set_pixmap(self._draw(boxes[order], scores[order], classes[order]))
        timing = f"yolo {ms:.0f} ms" + (f"   vit {vit_ms:.0f} ms" if vit_top else "")
        self.status.showMessage(f"{Path(self.image_path).name}   det {len(order)}   {timing}")

    # helpers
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
            p.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            if rank == 0:
                text = f"{self.model.names[int(classes[rank])]}  {scores[rank]:.0%}"
                # largest font (in image pixels) whose label still fits inside the image
                size = max(6, short // 34)
                while True:
                    p.setFont(QFont(MONO, -1, QFont.Bold))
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
                p.fillRect(rect, blue)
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
