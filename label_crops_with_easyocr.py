from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path
from typing import Optional, Tuple, List, Dict

from tqdm.auto import tqdm
import cv2
import easyocr


# -----------------------------
# CONFIG
# -----------------------------
CROPS_ROOT = Path(r"D:\FoldersWithLabels\Crops_from_20k_selected")

MISLABELED_ROOT = CROPS_ROOT / "Mislabeled_easyocr"
TRASH_DIR = MISLABELED_ROOT / "trash"
LOG_CSV = MISLABELED_ROOT / "mislabeled_copies.csv"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

RANKS = {"2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"}
SUITS = {"C", "D", "H", "S"}

# EasyOCR settings
GPU = True
LANGS = ["en"]

# Loop chunking only (EasyOCR doesn't truly batch-to-GPU like docTR)
BATCH_SIZE = 128

# --- Preprocessing approach (pad + big upscale) ---
PAD = 40                 # white border (pixels) BEFORE upscaling
UPSCALE = 10             # aggressive upscale factor
INTERP = cv2.INTER_CUBIC

# Restrict characters to ranks + common 10 confusables
# Include: digits 0/1, letters I/O (and lowercase), ranks JQKA
ALLOWLIST = "23456789JQKAIO10jqkaio"

# Multiple-rank disambiguation:
CONF_WIN_MIN = 0.70
CONF_GAP_MIN = 0.15


# -----------------------------
# HELPERS
# -----------------------------
def parse_class_folder_name(name: str) -> Optional[Tuple[str, str]]:
    s = name.strip().upper()
    m = re.fullmatch(r"(10|[2-9JQKA])([CDHS])", s)
    if not m:
        return None
    return m.group(1), m.group(2)


def safe_filename(name: str) -> str:
    return re.sub(r"[<>:\"/\\|?*\x00-\x1F]", "_", name)


RANK_TOKEN_RE = re.compile(r"^(10|[2-9JQKA])$")


def normalize_token(raw: str) -> str:
    t = (raw or "").strip().upper()
    # keep only alnum (removes punctuation + odd OCR chars)
    t = re.sub(r"[^A-Z0-9]", "", t)

    # common OCR confusions for "10"
    t = t.replace("IO", "10").replace("I0", "10").replace("1O", "10")
    t = t.replace("LO", "10").replace("L0", "10")  # optional (sometimes L looks like 1)

    return t


def standalone_rank(raw: str) -> Optional[str]:
    t = normalize_token(raw)
    if RANK_TOKEN_RE.fullmatch(t):
        return t
    return None


def choose_rank_from_words(words: List[Tuple[str, float]]) -> Tuple[Optional[str], float, List[Tuple[str, float]], str]:
    """
    Extract standalone ranks only; ignore other tokens.
    words: [(text, conf), ...]
    Returns (chosen_rank or None, chosen_conf, per_rank_best_conf list, reason)
    """
    per_rank_best: Dict[str, float] = {}
    for raw, conf in words:
        r = standalone_rank(raw)
        if r is None:
            continue
        per_rank_best[r] = max(per_rank_best.get(r, 0.0), float(conf))

    ranked = sorted(per_rank_best.items(), key=lambda x: x[1], reverse=True)

    if not ranked:
        return None, 0.0, [], "no_standalone_rank"

    if len(ranked) == 1:
        r, c = ranked[0]
        return r, float(c), ranked, "single_rank"

    (r1, c1), (r2, c2) = ranked[0], ranked[1]
    if c1 >= CONF_WIN_MIN and (c1 - c2) >= CONF_GAP_MIN:
        return r1, float(c1), ranked, "multi_rank_clear_winner"

    return None, float(c1), ranked, "multi_rank_ambiguous"


def iter_batches(items: List, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def preprocess_pad_and_upscale(bgr: "cv2.Mat") -> "cv2.Mat":
    """
    Approach: grayscale -> add white border -> aggressive upscale.
    No ROI. No thresholding.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if PAD and PAD > 0:
        gray = cv2.copyMakeBorder(
            gray, PAD, PAD, PAD, PAD,
            borderType=cv2.BORDER_CONSTANT,
            value=255
        )

    if UPSCALE and UPSCALE > 1:
        gray = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=INTERP)

    return gray


def easyocr_words(reader: easyocr.Reader, img_path: Path) -> List[Tuple[str, float]]:
    """
    OCR a single crop (full image) with EasyOCR and return [(text, conf), ...].
    Uses pad + big upscale approach.
    """
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return []

    img_for_ocr = preprocess_pad_and_upscale(bgr)

    # readtext returns [(box, text, conf), ...]
    out = reader.readtext(
        img_for_ocr,
        detail=1,
        allowlist=ALLOWLIST,
        paragraph=False,
    )

    words: List[Tuple[str, float]] = []
    for _box, text, conf in out:
        if text:
            words.append((text, float(conf)))
    return words


# -----------------------------
# MAIN
# -----------------------------
def main() -> None:
    if not CROPS_ROOT.exists():
        raise FileNotFoundError(f"Missing crops root: {CROPS_ROOT}")

    MISLABELED_ROOT.mkdir(parents=True, exist_ok=True)
    TRASH_DIR.mkdir(parents=True, exist_ok=True)

    reader = easyocr.Reader(LANGS, gpu=GPU)

    # Gather crop files under class folders (exclude mislabeled dirs)
    crop_files: List[Tuple[Path, str, str, str]] = []
    for class_dir in CROPS_ROOT.iterdir():
        if not class_dir.is_dir():
            continue
        if class_dir.name.lower() in {"mislabeled", "mislabeled_easyocr"}:
            continue

        parsed = parse_class_folder_name(class_dir.name)
        if not parsed:
            continue

        true_rank, true_suit = parsed
        true_class = f"{true_rank}{true_suit}"

        for p in class_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                crop_files.append((p, true_rank, true_suit, true_class))

    print(f"Found {len(crop_files)} crop images to OCR under: {CROPS_ROOT}")
    print(
        f"EasyOCR GPU={GPU} | Loop batch size: {BATCH_SIZE} | "
        f"PAD={PAD} | UPSCALE={UPSCALE} | allowlist={ALLOWLIST} | (no ROI, no binarize)"
    )

    log_rows: List[dict] = []
    copied_mismatched = 0
    copied_trash = 0

    for batch in tqdm(list(iter_batches(crop_files, BATCH_SIZE)), desc="OCR batches", unit="batch"):
        for img_path, true_rank, true_suit, true_class in batch:
            try:
                words = easyocr_words(reader, img_path)
            except Exception:
                words = []

            pred_rank, pred_conf, ranked_ranks, reason = choose_rank_from_words(words)

            if pred_rank is None:
                dest_name = safe_filename(f"{img_path.parent.name}__{img_path.name}")
                dest_path = TRASH_DIR / dest_name

                if not dest_path.exists():
                    shutil.copy2(img_path, dest_path)

                copied_trash += 1
                log_rows.append({
                    "decision": "trash",
                    "reason": reason,
                    "true_class": true_class,
                    "pred_rank": "",
                    "pred_conf": f"{pred_conf:.4f}",
                    "rank_candidates": ";".join([f"{r}:{c:.4f}" for r, c in ranked_ranks]),
                    "src_path": str(img_path),
                    "dest_path": str(dest_path),
                })
                continue

            if pred_rank != true_rank:
                dest_class = f"{pred_rank}{true_suit}".upper()
                dest_dir = MISLABELED_ROOT / dest_class
                dest_dir.mkdir(parents=True, exist_ok=True)

                dest_name = safe_filename(f"{img_path.parent.name}__{img_path.name}")
                dest_path = dest_dir / dest_name

                if not dest_path.exists():
                    shutil.copy2(img_path, dest_path)

                copied_mismatched += 1
                log_rows.append({
                    "decision": "mislabeled",
                    "reason": reason,
                    "true_class": true_class,
                    "pred_rank": pred_rank,
                    "pred_conf": f"{pred_conf:.4f}",
                    "rank_candidates": ";".join([f"{r}:{c:.4f}" for r, c in ranked_ranks]),
                    "src_path": str(img_path),
                    "dest_path": str(dest_path),
                })
                continue

            # match => do nothing

    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "decision", "reason", "true_class", "pred_rank", "pred_conf",
            "rank_candidates", "src_path", "dest_path"
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(log_rows)

    print("\nDone.")
    print(f"Mislabeled root: {MISLABELED_ROOT}")
    print(f"Trash dir: {TRASH_DIR}")
    print(f"Log CSV: {LOG_CSV}")
    print(f"Copied rank mismatches: {copied_mismatched}")
    print(f"Copied to trash (no/ambiguous rank): {copied_trash}")
    print("NOTE: Files are COPIED (shutil.copy2), originals are left in place.")


if __name__ == "__main__":
    main()
