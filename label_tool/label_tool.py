import os
import sys
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Set, Optional, Tuple, Dict
import re
from collections import Counter  # <-- ADDED

def read_last_reviewed_label_path(csv_path: Path) -> Optional[str]:
    if not csv_path.exists():
        return None
    last_lp = None
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lp = (row.get("label_path") or "").strip()
            if lp:
                last_lp = lp
    return last_lp

from PySide6.QtCore import Qt, QSize, QRectF, QPointF
from PySide6.QtGui import (
    QPixmap,
    QImage,
    QPainter,
    QPen,
    QFont,
    QColor,
    QKeySequence,
    QShortcut,
    QMouseEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QRadioButton,
    QSizePolicy,
    QMessageBox,
    QDialog,
    QDialogButtonBox,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
)

# -----------------------------
# CONFIG
# -----------------------------
INPUT_CSV = Path(r"sampled_20k_labels.csv")  # must contain column: label_path

OUT_DIR = Path(r".")  # directory
OUT_CSV = OUT_DIR / "sampled_20k_review.csv"

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]

# If your class order differs, set this to None (it will display numeric IDs).
ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
suits = "CDHS"
CLASS_NAMES = [f"{r}{s}" for s in suits for r in ranks]  # length 52

# Drawing parameters
BOX_PEN_WIDTH = 4
TEXT_FONT_PT = 16
# label ABOVE bbox (user request)
LABEL_ABOVE_PAD_PX = 6
LABEL_X_OFFSET = 4

MAX_TRIED_PATHS_SHOWN = 25

# Visual style
BRIGHT_GREEN = QColor(0, 255, 0)   # normal bbox + text
TEXT_OUTLINE = QColor(0, 0, 0)     # black outline for readability
SELECT_YELLOW = QColor(255, 255, 0)  # selected bbox color

# UI add/remove features
ENABLE_EDIT_MODE = True
HIT_TEST_PAD_PX = 6  # how close you need to click to select a box
ADD_BOX_MIN_SIZE_PX = 6  # ignore tiny drags


# -----------------------------
# DATA
# -----------------------------
@dataclass
class ReviewRow:
    label_path: str
    image_path: str
    decision: str   # "approve" | "deny"
    removed_labels: str  # JSON list
    added_labels: str    # JSON list
    timestamp: str


def ensure_csv_header(csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["label_path", "image_path", "decision", "removed_labels", "added_labels", "timestamp"],
        )
        writer.writeheader()


def append_row(csv_path: Path, row: ReviewRow):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["label_path", "image_path", "decision", "removed_labels", "added_labels", "timestamp"],
        )
        writer.writerow(
            {
                "label_path": row.label_path,
                "image_path": row.image_path,
                "decision": row.decision,
                "removed_labels": row.removed_labels,
                "added_labels": row.added_labels,
                "timestamp": row.timestamp,
            }
        )


def read_reviewed_label_paths(csv_path: Path) -> Set[str]:
    reviewed = set()
    if not csv_path.exists():
        return reviewed
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lp = (row.get("label_path") or "").strip()
            if lp:
                reviewed.add(lp)
    return reviewed


def remove_last_data_row(csv_path: Path) -> Optional[dict]:
    if not csv_path.exists():
        return None
    text = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(text) <= 1:
        return None
    header = text[0]
    rows = text[1:]
    removed = rows.pop()
    csv_path.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")
    keys = header.split(",")
    vals = removed.split(",")
    return dict(zip(keys, vals))


def read_input_rows(input_csv: Path) -> List[dict]:
    if not input_csv.exists():
        raise FileNotFoundError(f"INPUT_CSV not found: {input_csv.resolve()}")
    with open(input_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("INPUT_CSV has no header.")
        if "label_path" not in reader.fieldnames:
            raise ValueError("INPUT_CSV must contain a 'label_path' column.")
        return list(reader)


# -----------------------------
# LABEL->IMAGE RESOLUTION (YOUR RULES)
# -----------------------------
def try_swap_labels_to_images_debug(label_path: Path) -> Tuple[Optional[Path], List[Path]]:
    """
    Rules:
      - segment "labels" -> "images"
      - segment "labels_all_52_cards" -> "images"   (as you requested)
    Then try .txt -> image extensions.
    Also fallback: same folder as label file.
    """
    tried: List[Path] = []

    def swap_segment(seg: str) -> Optional[str]:
        low = seg.lower()
        if low == "labels":
            return "images"
        if low == "labels_all_52_cards":
            return "images"
        return None

    parts = list(label_path.parts)
    swapped_any = False
    new_parts = []
    for seg in parts:
        repl = swap_segment(seg)
        if repl is not None:
            new_parts.append(repl)
            swapped_any = True
        else:
            new_parts.append(seg)

    if swapped_any:
        base = Path(*new_parts).with_suffix("")
        for ext in IMAGE_EXTS:
            cand = base.with_suffix(ext)
            tried.append(cand)
            if cand.exists():
                return cand, tried

    base2 = label_path.with_suffix("")
    for ext in IMAGE_EXTS:
        cand = base2.with_suffix(ext)
        tried.append(cand)
        if cand.exists():
            return cand, tried

    return None, tried


# -----------------------------
# YOLO PARSING + GEOMETRY
# -----------------------------
def parse_yolo_labels(label_path: Path) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    try:
        lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return out

    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except Exception:
            continue
        out.append({"cls": cls, "xc": float(xc), "yc": float(yc), "w": float(w), "h": float(h)})
    return out


def yolo_to_rect_px(lbl: Dict[str, float], W: int, H: int) -> QRectF:
    bw = lbl["w"] * W
    bh = lbl["h"] * H
    x0 = (lbl["xc"] * W) - (bw / 2.0)
    y0 = (lbl["yc"] * H) - (bh / 2.0)
    return QRectF(x0, y0, bw, bh)


def rect_px_to_yolo(rect: QRectF, W: int, H: int, cls: int) -> Dict[str, float]:
    x0 = max(0.0, min(rect.x(), float(W - 1)))
    y0 = max(0.0, min(rect.y(), float(H - 1)))
    w = max(1.0, min(rect.width(), float(W) - x0))
    h = max(1.0, min(rect.height(), float(H) - y0))
    xc = (x0 + (w / 2.0)) / float(W)
    yc = (y0 + (h / 2.0)) / float(H)
    return {"cls": int(cls), "xc": float(xc), "yc": float(yc), "w": float(w) / float(W), "h": float(h) / float(H)}


# -----------------------------
# DRAWING
# -----------------------------
def class_name(cls: int) -> str:
    if CLASS_NAMES and 0 <= cls < len(CLASS_NAMES):
        return CLASS_NAMES[cls]
    return str(cls)


def draw_label_text_with_outline(painter: QPainter, x: int, y: int, text: str, color: QColor):
    outline_pen = QPen(TEXT_OUTLINE)
    outline_pen.setWidth(6)
    painter.setPen(outline_pen)
    painter.drawText(x, y, text)

    fill_pen = QPen(color)
    fill_pen.setWidth(2)
    painter.setPen(fill_pen)
    painter.drawText(x, y, text)


def draw_overlay(
    pix: QPixmap,
    labels: List[Dict[str, float]],
    selected_idx: Optional[int],
    draft_rect: Optional[QRectF],
) -> QPixmap:
    """
    - Normal bboxes bright green
    - Selected bbox yellow
    - Label text ABOVE bbox top-left (same color as bbox)
    - Draft rect (add mode) bright green
    """
    if pix.isNull():
        return pix

    img = pix.toImage().convertToFormat(QImage.Format_ARGB32)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing, True)

    font = QFont()
    font.setPointSize(TEXT_FONT_PT)
    font.setBold(True)
    painter.setFont(font)

    W, H = img.width(), img.height()

    for i, lbl in enumerate(labels):
        rect = yolo_to_rect_px(lbl, W, H)

        is_sel = (selected_idx is not None and i == selected_idx)
        color = SELECT_YELLOW if is_sel else BRIGHT_GREEN

        pen = QPen(color)
        pen.setWidth(BOX_PEN_WIDTH + (2 if is_sel else 0))
        painter.setPen(pen)
        painter.drawRect(rect)

        # label ABOVE box
        tx = int(rect.x()) + LABEL_X_OFFSET
        ty = int(rect.y()) - LABEL_ABOVE_PAD_PX
        if ty < TEXT_FONT_PT + 2:
            ty = int(rect.y()) + TEXT_FONT_PT + 2

        draw_label_text_with_outline(painter, tx, ty, class_name(int(lbl["cls"])), color)

    if draft_rect is not None:
        pen = QPen(BRIGHT_GREEN)
        pen.setWidth(2)
        painter.setPen(pen)
        painter.drawRect(draft_rect)

    painter.end()
    return QPixmap.fromImage(img)


# -----------------------------
# SEARCHABLE CLASS PICKER
# -----------------------------
def _normalize_card_query(s: str) -> str:
    if not s:
        return ""
    s = s.strip().lower()
    s = s.replace(" ", "").replace("-", "").replace("_", "")
    s = s.replace("♣", "c").replace("♦", "d").replace("♥", "h").replace("♠", "s")
    s = s.replace("clubs", "c").replace("club", "c")
    s = s.replace("diamonds", "d").replace("diamond", "d")
    s = s.replace("hearts", "h").replace("heart", "h")
    s = s.replace("spades", "s").replace("spade", "s")
    return s


def ask_class_id(parent: QWidget) -> Optional[int]:
    dlg = QDialog(parent)
    dlg.setWindowTitle("Select class")

    search = QLineEdit(dlg)
    search.setPlaceholderText("Search e.g. 8c, 10d, qs, ah...")

    lst = QListWidget(dlg)
    lst.setUniformItemSizes(True)

    items: List[Tuple[int, str]] = []
    if CLASS_NAMES:
        for i, name in enumerate(CLASS_NAMES):
            items.append((i, name))
    else:
        for i in range(200):
            items.append((i, str(i)))

    def refill(filter_text: str):
        lst.clear()
        q = _normalize_card_query(filter_text)

        if not q:
            for cid, name in items:
                it = QListWidgetItem(f"{cid}: {name}")
                it.setData(Qt.UserRole, cid)
                lst.addItem(it)
            if lst.count():
                lst.setCurrentRow(0)
            return

        for cid, name in items:
            norm = _normalize_card_query(name)
            display = f"{cid}: {name}"
            if q in norm or q in _normalize_card_query(display):
                it = QListWidgetItem(display)
                it.setData(Qt.UserRole, cid)
                lst.addItem(it)

        if lst.count():
            lst.setCurrentRow(0)

    def accept_current():
        cur = lst.currentItem()
        if cur is None and lst.count() > 0:
            cur = lst.item(0)
        if cur is None:
            return
        dlg.setProperty("selected_cid", int(cur.data(Qt.UserRole)))
        dlg.accept()

    search.textChanged.connect(refill)
    search.returnPressed.connect(accept_current)
    lst.itemDoubleClicked.connect(lambda _: accept_current())

    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=dlg)
    buttons.accepted.connect(accept_current)
    buttons.rejected.connect(dlg.reject)

    layout = QVBoxLayout(dlg)
    layout.addWidget(search)
    layout.addWidget(lst)
    layout.addWidget(buttons)

    refill("")
    search.setFocus()

    if dlg.exec() == QDialog.Accepted:
        val = dlg.property("selected_cid")
        return int(val) if val is not None else None
    return None


# -----------------------------
# UI CANVAS
# -----------------------------
class ImageCanvas(QLabel):
    """
    Selecting an existing bbox by clicking.
    Add mode: click+drag to create new bbox (starts exactly at mouse-down).
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(QSize(600, 400))
        self.setStyleSheet("background:#111")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._mode = "select"  # "select" | "add"
        self._dragging = False
        self._drag_start_img: Optional[QPointF] = None
        self._draft_rect_img: Optional[QRectF] = None

        self._display_pix: Optional[QPixmap] = None
        self._img_w = 0
        self._img_h = 0

        self._img_to_widget_scale = 1.0
        self._img_offset_x = 0.0
        self._img_offset_y = 0.0

        self.on_click_img_point = None
        self.on_draft_rect_changed = None
        self.on_new_rect_finished = None

    def set_mode(self, mode: str):
        self._mode = mode
        self._dragging = False
        self._drag_start_img = None
        self._draft_rect_img = None
        if self.on_draft_rect_changed:
            self.on_draft_rect_changed(None)

    def set_display_pixmap(self, pix: Optional[QPixmap], img_w: int, img_h: int):
        self._display_pix = pix
        self._img_w = img_w
        self._img_h = img_h
        self._recompute_mapping()
        if pix:
            super().setPixmap(pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            super().setPixmap(QPixmap())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._recompute_mapping()
        if self._display_pix:
            super().setPixmap(self._display_pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _recompute_mapping(self):
        if not self._img_w or not self._img_h:
            self._img_to_widget_scale = 1.0
            self._img_offset_x = 0.0
            self._img_offset_y = 0.0
            return

        w = self.width()
        h = self.height()
        scale = min(w / float(self._img_w), h / float(self._img_h))
        disp_w = self._img_w * scale
        disp_h = self._img_h * scale

        self._img_to_widget_scale = scale
        self._img_offset_x = (w - disp_w) / 2.0
        self._img_offset_y = (h - disp_h) / 2.0

    def _widget_to_img(self, pos) -> Optional[QPointF]:
        if not self._img_w or not self._img_h:
            return None
        xw = float(pos.x())
        yw = float(pos.y())
        xi = (xw - self._img_offset_x) / self._img_to_widget_scale
        yi = (yw - self._img_offset_y) / self._img_to_widget_scale
        if xi < 0 or yi < 0 or xi > self._img_w or yi > self._img_h:
            return None
        return QPointF(xi, yi)

    def mousePressEvent(self, e: QMouseEvent):
        if e.button() != Qt.LeftButton:
            return
        p = self._widget_to_img(e.position())
        if p is None:
            return

        if self._mode == "select":
            if self.on_click_img_point:
                self.on_click_img_point(p)
            return

        if self._mode == "add":
            self._dragging = True
            self._drag_start_img = p
            self._draft_rect_img = QRectF(p, p)
            if self.on_draft_rect_changed:
                self.on_draft_rect_changed(self._draft_rect_img)

    def mouseMoveEvent(self, e: QMouseEvent):
        if not self._dragging or self._mode != "add":
            return
        p = self._widget_to_img(e.position())
        if p is None or self._drag_start_img is None:
            return

        x0 = min(self._drag_start_img.x(), p.x())
        y0 = min(self._drag_start_img.y(), p.y())
        x1 = max(self._drag_start_img.x(), p.x())
        y1 = max(self._drag_start_img.y(), p.y())
        self._draft_rect_img = QRectF(QPointF(x0, y0), QPointF(x1, y1))
        if self.on_draft_rect_changed:
            self.on_draft_rect_changed(self._draft_rect_img)

    def mouseReleaseEvent(self, e: QMouseEvent):
        if e.button() != Qt.LeftButton:
            return
        if self._mode != "add" or not self._dragging:
            return

        self._dragging = False
        rect = self._draft_rect_img
        self._drag_start_img = None
        self._draft_rect_img = None
        if self.on_draft_rect_changed:
            self.on_draft_rect_changed(None)

        if rect is None:
            return
        if rect.width() < ADD_BOX_MIN_SIZE_PX or rect.height() < ADD_BOX_MIN_SIZE_PX:
            return
        if self.on_new_rect_finished:
            self.on_new_rect_finished(rect)


# -----------------------------
# MAIN WIDGET
# -----------------------------
class LabelOverlayReviewer(QWidget):
    def __init__(self, input_rows: List[dict], out_csv: Path):
        super().__init__()
        self.setWindowTitle("Label Overlay Review (Approve / Deny + Edit)")

        self.input_rows = input_rows
        self.out_csv = out_csv
        ensure_csv_header(out_csv)

        self.reviewed = read_reviewed_label_paths(out_csv)

        # overall order (input CSV order)
        self.order_index: Dict[str, int] = {}
        for i, r in enumerate(self.input_rows):
            lp = (r.get("label_path") or "").strip()
            if lp and lp not in self.order_index:
                self.order_index[lp] = i
        self.total_count = len(self.order_index)

        self.queue: List[dict] = []
        for row in input_rows:
            lp = (row.get("label_path") or "").strip()
            if not lp:
                continue
            if lp in self.reviewed:
                continue
            self.queue.append(row)

        # Resume from the item AFTER the last saved review
        last_reviewed = read_last_reviewed_label_path(self.out_csv)
        if last_reviewed:
            # map label_path -> position in the original input order
            order_index: Dict[str, int] = {}
            for i, r in enumerate(self.input_rows):
                lp = (r.get("label_path") or "").strip()
                if lp and lp not in order_index:
                    order_index[lp] = i

            last_i = order_index.get(last_reviewed, None)
            if last_i is not None:
                # find first unreviewed whose original index is AFTER last reviewed
                best = None
                best_orig_i = None
                for qi, r in enumerate(self.queue):
                    lp = (r.get("label_path") or "").strip()
                    oi = order_index.get(lp, None)
                    if oi is None:
                        continue
                    if oi > last_i and (best_orig_i is None or oi < best_orig_i):
                        best = qi
                        best_orig_i = oi
                self.idx = best if best is not None else 0
            else:
                self.idx = 0
        else:
            self.idx = 0

        self.last_mode = "approve"

        # --- ADDED: prev frame counter + diff label ---
        self._prev_counter: Optional[Counter] = None  # previous frame's FINAL labels (after edits) when saved

        self.diff_label = QLabel()
        self.diff_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.diff_label.setWordWrap(True)
        self.diff_label.setStyleSheet("color:#ddd; font-size:16px; padding:6px; background:#222;")
        self.diff_label.setText("Change: n/a | Added: (n/a) | Removed: (n/a)")
        # ---------------------------------------------

        self._img_path: Optional[Path] = None
        self._label_path: Optional[Path] = None
        self._pix_original: Optional[QPixmap] = None
        self._pix_overlay: Optional[QPixmap] = None
        self._img_w = 0
        self._img_h = 0

        self._labels: List[Dict[str, float]] = []
        self._selected_idx: Optional[int] = None
        self._removed: List[Dict[str, float]] = []
        self._added: List[Dict[str, float]] = []
        self._draft_rect_img: Optional[QRectF] = None
        self._mode = "select"

        self.canvas = ImageCanvas(self)
        self.canvas.on_click_img_point = self._handle_click_img_point
        self.canvas.on_draft_rect_changed = self._handle_draft_rect_changed
        self.canvas.on_new_rect_finished = self._handle_new_rect_finished

        self.status_label = QLabel()
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.approve_radio = QRadioButton("Approve")
        self.deny_radio = QRadioButton("Deny")
        self.approve_radio.setChecked(True)

        decision_box = QGroupBox("Decision")
        dl = QHBoxLayout()
        dl.addWidget(self.approve_radio)
        dl.addWidget(self.deny_radio)
        decision_box.setLayout(dl)

        self.btn_toggle_mode = QPushButton("")  # set by _sync_mode_ui
        self.btn_remove_sel = QPushButton("Remove Selected (Del)")
        self.btn_clear_edits = QPushButton("Clear Edits (C)")

        self.btn_toggle_mode.clicked.connect(self.toggle_mode)
        self.btn_remove_sel.clicked.connect(self.remove_selected)
        self.btn_clear_edits.clicked.connect(self.clear_edits)

        edit_box = QGroupBox("Edit labels")
        el = QHBoxLayout()
        el.addWidget(self.btn_toggle_mode)
        el.addWidget(self.btn_remove_sel)
        el.addWidget(self.btn_clear_edits)
        edit_box.setLayout(el)

        btn_next = QPushButton("Save + Next (N)")
        btn_back = QPushButton("Back (B)")
        btn_undo = QPushButton("Undo (U)")
        btn_quit = QPushButton("Quit")

        btn_next.clicked.connect(self.save_and_next)
        btn_back.clicked.connect(self.go_back)
        btn_undo.clicked.connect(self.undo_last_save)
        btn_quit.clicked.connect(self.close)

        bl = QHBoxLayout()
        bl.addWidget(btn_back)
        bl.addWidget(btn_undo)
        bl.addWidget(btn_next)
        bl.addWidget(btn_quit)

        layout = QVBoxLayout(self)
        layout.addWidget(self.diff_label)  # <-- ADDED (above image)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.status_label)
        layout.addWidget(decision_box)
        layout.addWidget(edit_box)
        layout.addLayout(bl)

        QShortcut(QKeySequence("A"), self, self.quick_approve)
        QShortcut(QKeySequence("D"), self, self.quick_deny)
        QShortcut(QKeySequence("N"), self, self.save_and_next)
        QShortcut(QKeySequence("B"), self, self.go_back)
        QShortcut(QKeySequence("U"), self, self.undo_last_save)

        QShortcut(QKeySequence("M"), self, self.toggle_mode)
        QShortcut(QKeySequence(Qt.Key_Delete), self, self.remove_selected)
        QShortcut(QKeySequence("C"), self, self.clear_edits)

        self._sync_mode_ui()
        self._render_current()

    def _overall_counter_text(self) -> str:
        if not self._label_path:
            return f"?/{self.total_count}"
        i = self.order_index.get(str(self._label_path), None)
        if i is None:
            return f"?/{self.total_count}"
        return f"{i+1}/{self.total_count}"

    # --- ADDED: helpers for diff label ---
    def _labels_counter(self, labels: List[Dict[str, float]]) -> Counter:
        return Counter(int(lbl["cls"]) for lbl in labels)

    def _format_counter_as_cards(self, c: Counter) -> str:
        if not c:
            return "(none)"
        parts = []
        for cls_id in sorted(c.keys()):
            name = class_name(int(cls_id))
            n = c[cls_id]
            parts.append(f"{name}×{n}" if n > 1 else name)
        return ", ".join(parts)

    def _update_diff_label(self, curr_labels: List[Dict[str, float]]):
        curr = self._labels_counter(curr_labels)

        if self._prev_counter is None:
            self.diff_label.setText("Change: n/a | Added: (n/a) | Removed: (n/a)")
            return

        change = "same" if curr == self._prev_counter else "different"
        added = curr - self._prev_counter
        removed = self._prev_counter - curr

        self.diff_label.setText(
            f"Change: {change} | Added: {self._format_counter_as_cards(added)} | Removed: {self._format_counter_as_cards(removed)}"
        )
    # -------------------------------------

    def _sync_mode_ui(self):
        # If currently add mode, button should offer Select mode; and vice versa.
        if self._mode == "add":
            self.btn_toggle_mode.setText("Select Mode (M)")
        else:
            self.btn_toggle_mode.setText("Add Mode (M)")

        # Tell canvas current mode too
        self.canvas.set_mode(self._mode)

    def toggle_mode(self):
        if not ENABLE_EDIT_MODE:
            return
        self._mode = "add" if self._mode != "add" else "select"
        self._draft_rect_img = None
        self._selected_idx = None
        self._sync_mode_ui()
        self._refresh_overlay()

    def remove_selected(self):
        if not ENABLE_EDIT_MODE:
            return
        if self._selected_idx is None or not (0 <= self._selected_idx < len(self._labels)):
            return
        lbl = self._labels.pop(self._selected_idx)
        self._removed.append(lbl)
        self._selected_idx = None
        self._refresh_overlay()

    def clear_edits(self):
        if not ENABLE_EDIT_MODE:
            return
        if self._label_path and self._label_path.exists():
            self._labels = parse_yolo_labels(self._label_path)
        else:
            self._labels = []
        self._removed = []
        self._added = []
        self._selected_idx = None
        self._draft_rect_img = None
        self._mode = "select"
        self._sync_mode_ui()
        self._refresh_overlay()

    def _handle_click_img_point(self, p: QPointF):
        if not self._pix_original:
            return
        best_i = None
        W, H = self._img_w, self._img_h
        for i, lbl in enumerate(self._labels):
            rect = yolo_to_rect_px(lbl, W, H).adjusted(-HIT_TEST_PAD_PX, -HIT_TEST_PAD_PX, HIT_TEST_PAD_PX, HIT_TEST_PAD_PX)
            if rect.contains(p):
                best_i = i
                break
        self._selected_idx = best_i
        self._refresh_overlay()

    def _handle_draft_rect_changed(self, rect: Optional[QRectF]):
        self._draft_rect_img = rect
        self._refresh_overlay()

    def _handle_new_rect_finished(self, rect_img: QRectF):
        if not self._pix_original:
            return
        cid = ask_class_id(self)
        if cid is None:
            return
        new_lbl = rect_px_to_yolo(rect_img, self._img_w, self._img_h, cid)
        self._labels.append(new_lbl)
        self._added.append(new_lbl)
        self._selected_idx = None
        self._draft_rect_img = None
        self._refresh_overlay()

    def _format_tried_paths(self, tried: List[Path]) -> str:
        if not tried:
            return "(none)"
        show = tried[:MAX_TRIED_PATHS_SHOWN]
        lines = "\n".join([f"  - {p}" for p in show])
        if len(tried) > MAX_TRIED_PATHS_SHOWN:
            lines += f"\n  ... ({len(tried) - MAX_TRIED_PATHS_SHOWN} more)"
        return lines

    def _refresh_overlay(self):
        if not self._pix_original:
            self.canvas.set_display_pixmap(None, 0, 0)
            return
        overlay = draw_overlay(self._pix_original, self._labels, self._selected_idx, self._draft_rect_img)
        self._pix_overlay = overlay
        self.canvas.set_display_pixmap(self._pix_overlay, self._img_w, self._img_h)
        self._update_status_text()

    def _update_status_text(self):
        if not self._label_path:
            return
        removed_json = json.dumps(self._removed, separators=(",", ":"))
        added_json = json.dumps(self._added, separators=(",", ":"))
        lines = [
            self._overall_counter_text(),
            f"mode: {self._mode}",
            f"label: {self._label_path}",
            f"image: {self._img_path if self._img_path else '[none]'}",
            f"boxes (current): {len(self._labels)}",
            f"removed: {len(self._removed)}  added: {len(self._added)}",
            f"removed_labels_json: {removed_json[:250]}{'...' if len(removed_json) > 250 else ''}",
            f"added_labels_json: {added_json[:250]}{'...' if len(added_json) > 250 else ''}",
        ]
        self.status_label.setText("\n".join(lines))

    def _render_current(self):
        if self.idx >= len(self.queue):
            self.canvas.setText("✅ Done")
            self.status_label.setText(f"Reviewed all items.\nOutput: {self.out_csv.resolve()}")
            self._pix_original = None
            self._pix_overlay = None
            self._img_path = None
            self._label_path = None
            self.diff_label.setText("Change: n/a | Added: (n/a) | Removed: (n/a)")  # <-- ADDED
            return

        row = self.queue[self.idx]
        label_path = Path((row.get("label_path") or "").strip())
        img_path, tried = try_swap_labels_to_images_debug(label_path) if label_path else (None, [])
        tried_str = self._format_tried_paths(tried)

        self._label_path = label_path
        self._img_path = img_path

        self._removed = []
        self._added = []
        self._selected_idx = None
        self._draft_rect_img = None
        self._mode = "select"
        self._sync_mode_ui()

        if not label_path.exists():
            self.canvas.setText("⚠️ Missing label file")
            self.status_label.setText(
                f"{self._overall_counter_text()}\n"
                f"label: {label_path}\n"
                f"image (found): {img_path if img_path else '[none]'}\n"
                f"TRIED:\n{tried_str}"
            )
            self._pix_original = None
            self._pix_overlay = None
            self.canvas.set_display_pixmap(None, 0, 0)
            self._update_diff_label([])  # <-- ADDED
            return

        if not img_path or not img_path.exists():
            self.canvas.setText("⚠️ Missing image file")
            self.status_label.setText(
                f"{self._overall_counter_text()}\n"
                f"label: {label_path}\n"
                f"image (found): {img_path if img_path else '[none]'}\n"
                f"TRIED:\n{tried_str}"
            )
            self._pix_original = None
            self._pix_overlay = None
            self.canvas.set_display_pixmap(None, 0, 0)
            self._update_diff_label([])  # <-- ADDED
            return

        pix = QPixmap(str(img_path))
        if pix.isNull():
            self.canvas.setText("⚠️ Could not load image")
            self._pix_original = None
            self._pix_overlay = None
            self.canvas.set_display_pixmap(None, 0, 0)
            self._update_diff_label([])  # <-- ADDED
            return

        self._pix_original = pix
        self._img_w = pix.width()
        self._img_h = pix.height()

        self._labels = parse_yolo_labels(label_path)

        # <-- ADDED: update diff label for current frame vs previous saved frame
        self._update_diff_label(self._labels)

        if self.last_mode == "deny":
            self.deny_radio.setChecked(True)
        else:
            self.approve_radio.setChecked(True)

        self._refresh_overlay()
        self.status_label.setText(self.status_label.text() + "\nTRIED:\n" + tried_str)

    def quick_approve(self):
        self.approve_radio.setChecked(True)
        self.save_and_next()

    def quick_deny(self):
        self.deny_radio.setChecked(True)

    def save_and_next(self):
        if self.idx >= len(self.queue):
            return
        if not self._label_path:
            return

        decision = "approve" if self.approve_radio.isChecked() else "deny"
        self.last_mode = decision

        removed_json = json.dumps(self._removed, separators=(",", ":"))
        added_json = json.dumps(self._added, separators=(",", ":"))

        append_row(
            self.out_csv,
            ReviewRow(
                label_path=str(self._label_path),
                image_path=str(self._img_path) if self._img_path else "",
                decision=decision,
                removed_labels=removed_json,
                added_labels=added_json,
                timestamp=datetime.now().isoformat(timespec="seconds"),
            ),
        )

        # <-- ADDED: store FINAL labels from this frame for diffing against next frame
        self._prev_counter = self._labels_counter(self._labels)

        self.idx += 1
        self._render_current()

    def go_back(self):
        if self.idx > 0:
            self.idx -= 1
            self._render_current()

    def undo_last_save(self):
        removed = remove_last_data_row(self.out_csv)
        if not removed:
            return

        undone_label = (removed.get("label_path") or "").strip()

        self.reviewed = read_reviewed_label_paths(self.out_csv)
        self.queue = []
        for r in self.input_rows:
            lp = (r.get("label_path") or "").strip()
            if not lp:
                continue
            if lp in self.reviewed:
                continue
            self.queue.append(r)

        if undone_label:
            for i, r in enumerate(self.queue):
                if (r.get("label_path") or "").strip() == undone_label:
                    self.idx = i
                    break
            else:
                self.idx = max(0, len(self.queue) - 1)
        else:
            self.idx = max(0, len(self.queue) - 1)

        self._render_current()


def main():
    app = QApplication(sys.argv)
    rows = read_input_rows(INPUT_CSV)
    w = LabelOverlayReviewer(rows, OUT_CSV)
    w.resize(1600, 1000)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
