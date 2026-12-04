"""Car model detector: desktop app to test the two trained models side by side on your own images.

HOW TO RUN: open this file in VS Code and click "Run Python File" (▶),
with the .venv interpreter selected.

Two models answer for every image, independently:
  * YOLO11s (detector)        finds the car(s), draws boxes, gives a class per box
  * ViT-B/16 (classifier)     looks at the WHOLE image (as in training) and gives its top-5
The verdict says whether they agree. On the Stanford Cars test set they agree on ~91 % of images.

Features
  * open an image (button) or drag & drop it onto the window
  * the model runs in a background thread, so the window never freezes
  * the image is shown with its boxes; the table lists every detection with its
    car model, confidence, brand, country of origin, body type and year
  * confidence threshold slider; the image is re-predicted when it changes
  * choose another YOLO weights file (e.g. last.pt) or another ViT run folder
    (a folder of outputs/vit/ containing best.pt + test_metrics.json)
  * if the ViT run is missing, the app still works with YOLO alone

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
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPushButton, QSlider, QSplitter, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "outputs" / "train" / "yolo11s_cars" / "weights" / "best.pt"
DEFAULT_VIT_RUN = ROOT / "outputs" / "vit" / "vit_b16_384_improved"
CLASS_META_FILE = ROOT / "data" / "stanford_cars" / "annotations" / "test.json"
IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.webp)"
TOP_COLOR, OTHER_COLOR = QColor("#16a34a"), QColor("#9ca3af")
VIT_COLOR = QColor("#2563eb")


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
    settings). Returns (predict_fn, names) or None if the run folder is incomplete."""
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
    return predict, f"{run_dir.name} ({model_id.split('/')[-1]}, {size} px)"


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


class ImageView(QLabel):
    """Shows a pixmap scaled to the widget, keeping its aspect ratio."""

    def __init__(self) -> None:
        super().__init__("Open an image or drop it here")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setStyleSheet("QLabel{background:#111827;color:#9ca3af;font-size:16px;border-radius:8px}")
        self._pixmap: QPixmap | None = None

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self._rescale()

    def resizeEvent(self, event) -> None:
        self._rescale()
        super().resizeEvent(event)

    def _rescale(self) -> None:
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Car model detector: YOLO11s vs ViT-B/16 (Stanford Cars)")
        self.resize(1200, 720)
        self.setAcceptDrops(True)
        self.model = None
        self.vit = None            # predict function of the ViT, or None
        self.meta = load_class_metadata()
        self.image_path: str | None = None
        self.image_bgr: np.ndarray | None = None
        self.worker: Worker | None = None

        # --- model row ---
        self.weights_edit = QLineEdit(str(DEFAULT_WEIGHTS))
        browse_w = QPushButton("Browse…")
        browse_w.clicked.connect(self.choose_weights)
        self.vit_edit = QLineEdit(str(DEFAULT_VIT_RUN))
        browse_v = QPushButton("Browse…")
        browse_v.clicked.connect(self.choose_vit)
        load_w = QPushButton("Load models")
        load_w.clicked.connect(self.load_model)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("YOLO weights:"))
        model_row.addWidget(self.weights_edit, 1)
        model_row.addWidget(browse_w)
        model_row.addWidget(QLabel("ViT run:"))
        model_row.addWidget(self.vit_edit, 1)
        model_row.addWidget(browse_v)
        model_row.addWidget(load_w)

        # --- controls row ---
        self.open_btn = QPushButton("Open image…")
        self.open_btn.setStyleSheet("QPushButton{font-weight:600;padding:8px 18px}")
        self.open_btn.clicked.connect(self.choose_image)
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 95)
        self.conf_slider.setValue(10)
        self.conf_label = QLabel("Min confidence: 0.10")
        self.conf_slider.valueChanged.connect(lambda v: self.conf_label.setText(f"Min confidence: {v / 100:.2f}"))
        self.conf_slider.sliderReleased.connect(self.predict)
        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(self.open_btn)
        ctrl_row.addSpacing(20)
        ctrl_row.addWidget(self.conf_label)
        ctrl_row.addWidget(self.conf_slider, 1)

        # --- image + results ---
        self.view = ImageView()
        self.verdict = QLabel("No prediction yet")
        self.verdict.setWordWrap(True)
        self.verdict.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.verdict.setTextFormat(Qt.RichText)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["#", "Car model", "Confidence", "Brand", "Country", "Body", "Year"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.vit_table = QTableWidget(0, 4)
        self.vit_table.setHorizontalHeaderLabels(["#", "Car model (ViT, whole image)", "Probability", "Brand"])
        self.vit_table.verticalHeader().setVisible(False)
        self.vit_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.vit_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        note = QLabel("Closed-set models: they can only answer one of the 195 Stanford Cars classes "
                      "(mostly 1991–2012). A newer car will still get a name, and it will be wrong.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#6b7280")
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(self.verdict)
        rl.addWidget(QLabel("<b>YOLO11s</b> detections"))
        rl.addWidget(self.table, 1)
        rl.addWidget(QLabel("<b>ViT-B/16</b> top-5"))
        rl.addWidget(self.vit_table, 1)
        rl.addWidget(note)
        splitter = QSplitter()
        splitter.addWidget(self.view)
        splitter.addWidget(right)
        splitter.setSizes([700, 500])

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.addLayout(model_row)
        layout.addLayout(ctrl_row)
        layout.addWidget(splitter, 1)
        self.setCentralWidget(root)
        self.status = self.statusBar()

        self.load_model()

    # ---------------------------------------------------------------- model
    def choose_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose weights", str(ROOT / "outputs" / "train"), "PyTorch (*.pt)")
        if path:
            self.weights_edit.setText(path)
            self.load_model()

    def choose_vit(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose a ViT run folder", str(ROOT / "outputs" / "vit"))
        if path:
            self.vit_edit.setText(path)
            self.load_model()

    def load_model(self) -> None:
        if self.worker and self.worker.isRunning():
            return
        path = Path(self.weights_edit.text())
        if not path.exists():
            self.status.showMessage(f"Weights not found: {path}  (train the model first)")
            return
        self.status.showMessage("Loading models…")
        self.open_btn.setEnabled(False)

        def _load(p: str, vit_dir: str):
            import torch
            from ultralytics import YOLO
            m = YOLO(p)
            m.predict(np.zeros((640, 640, 3), np.uint8), verbose=False)  # warm-up (CUDA init)
            vit = load_vit(Path(vit_dir))
            return m, vit, ("GPU: " + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "CPU"

        self._start(_load, self._on_model_loaded, str(path), self.vit_edit.text())

    def _on_model_loaded(self, result) -> None:
        self.model, vit, device = result
        self.vit, vit_desc = vit if vit else (None, "not found, YOLO only")
        self.open_btn.setEnabled(True)
        self.status.showMessage(f"YOLO: {len(self.model.names)} classes · ViT: {vit_desc} · {device}")
        if self.image_bgr is not None:
            self.predict()

    # ---------------------------------------------------------------- image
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
        self.view.set_pixmap(self._to_pixmap(self.image_bgr))
        self.predict()

    # ---------------------------------------------------------------- prediction
    def predict(self) -> None:
        if self.model is None or self.image_bgr is None or (self.worker and self.worker.isRunning()):
            return
        conf = self.conf_slider.value() / 100
        self.status.showMessage("Predicting…")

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
        self.table.setRowCount(len(order))
        for row, i in enumerate(order):
            name = names[int(classes[i])]
            m = self.meta.get(name, {})
            values = [str(row + 1), name, f"{scores[i]:.1%}", m.get("make", ""), m.get("country", ""),
                      m.get("body_coarse", ""), str(m.get("year", ""))]
            for col, v in enumerate(values):
                item = QTableWidgetItem(v)
                if row == 0:
                    item.setForeground(TOP_COLOR)
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)

        # ViT table
        self.vit_table.setRowCount(len(vit_top))
        for row, (name, p) in enumerate(vit_top):
            values = [str(row + 1), name, f"{p:.1%}", self.meta.get(name, {}).get("make", "")]
            for col, v in enumerate(values):
                item = QTableWidgetItem(v)
                if row == 0:
                    item.setForeground(VIT_COLOR)
                self.vit_table.setItem(row, col, item)
        self.vit_table.resizeColumnsToContents()
        self.vit_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)

        # verdict: both answers + agreement
        yolo_name = names[int(classes[order[0]])] if len(order) else None
        vit_name = vit_top[0][0] if vit_top else None
        lines = [f"<span style='color:{TOP_COLOR.name()}'>YOLO: "
                 + (f"{yolo_name} ({scores[order[0]]:.1%})" if yolo_name else "no car above the threshold") + "</span>"]
        if vit_top:
            lines.append(f"<span style='color:{VIT_COLOR.name()}'>ViT: {vit_name} ({vit_top[0][1]:.1%})</span>")
            if yolo_name is None:
                agree = "Only the ViT gives an answer"
            elif yolo_name == vit_name:
                agree = "✔ Both models agree"
            elif self.meta.get(yolo_name, {}).get("make") == self.meta.get(vit_name, {}).get("make"):
                agree = "≈ Same brand, different model"
            elif yolo_name in [n for n, _ in vit_top]:
                agree = "✘ Disagree (YOLO's answer is in the ViT top-5)"
            else:
                agree = "✘ The models disagree"
            lines.append(f"<span style='color:#374151'>{agree}</span>")
        self.verdict.setText("<br>".join(lines))
        self.view.set_pixmap(self._draw(boxes[order], scores[order], classes[order]))
        timing = f"YOLO {ms:.0f} ms" + (f" · ViT {vit_ms:.0f} ms" if vit_top else "")
        self.status.showMessage(f"{len(order)} detection(s) · {timing} · {Path(self.image_path).name}")

    # ---------------------------------------------------------------- helpers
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
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        thick = max(2, int(min(pix.width(), pix.height()) / 200))
        font = QFont("Segoe UI", max(10, int(min(pix.width(), pix.height()) / 40)), QFont.Bold)
        p.setFont(font)
        for rank in reversed(range(len(boxes))):  # draw the best box last, on top
            x0, y0, x1, y1 = boxes[rank]
            color = TOP_COLOR if rank == 0 else OTHER_COLOR
            pen = QPen(color, thick if rank == 0 else max(1, thick // 2))
            if rank:
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            p.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            if rank == 0:
                label = f"{self.model.names[int(classes[rank])]}  {scores[rank]:.0%}"
                rect = p.fontMetrics().boundingRect(label).adjusted(-6, -4, 6, 4)
                rect.moveTopLeft(QRectF(x0, max(0, y0 - rect.height()), 0, 0).topLeft().toPoint())
                p.fillRect(rect, color)
                p.setPen(QColor("white"))
                p.drawText(rect, Qt.AlignCenter, label)
        p.end()
        return pix


def main() -> None:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
