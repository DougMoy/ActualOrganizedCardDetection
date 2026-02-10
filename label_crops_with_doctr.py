from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import torch
from tqdm.auto import tqdm
from doctr.io import DocumentFile
from doctr.models import ocr_predictor


# -----------------------------
# CONFIG
# -----------------------------
CROPS_ROOT = Path(r"D:\FoldersWithLabels\Crops_from_20k_selected")

MISLABELED_ROOT = CROPS_ROOT / "Mislabeled"
TRASH_DIR = MISLABELED_ROOT / "trash"
LOG_CSV = MISLABELED_ROOT / "mislabeled_copies.csv"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

RANKS = {"2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"}
SUITS = {"C", "D", "H", "S"}

# docTR model choices
DET_ARCH = "db_mobilenet_v3_large"
RECO_ARCH = "crnn_mobilenet_v3_small"

# Batching
BATCH_SIZE = 32  # try 16/32/64; increase until VRAM becomes a problem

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
    t = re.sub(r"^[^\w]+|[^\w]+$", "", t)  # strip leading/trailing punctuation
    t = t.replace("IO", "10").replace("I0", "10").replace("1O", "10")
    return t


def standalone_rank(raw: str) -> Optional[str]:
    t = normalize_token(raw)
    if RANK_TOKEN_RE.fullmatch(t):
        return t
    return None


def choose_rank_from_words(words: List[Tuple[str, float]]) -> Tuple[Optional[str], float, List[Tuple[str, float]], str]:
    """
    Extract standalone ranks only; ignore other tokens.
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


def ocr_words_doctr_batched(predictor, img_paths: List[Path]) -> List[List[Tuple[str, float]]]:
    """
    Run docTR on a batch of image paths.
    Returns list-of-list where each sublist is [(word, conf), ...] for that image (same order).
    """
    doc = DocumentFile.from_images([str(p) for p in img_paths])
    with torch.inference_mode():
        result = predictor(doc)
    exported = result.export()

    pages = exported.get("pages", [])
    # pages length should match number of input images
    out: List[List[Tuple[str, float]]] = []
    for page in pages:
        words_out: List[Tuple[str, float]] = []
        for block in page.get("blocks", []):
            for line in block.get("lines", []):
                for w in line.get("words", []):
                    val = w.get("value", "")
                    conf = float(w.get("confidence", 0.0))
                    if val:
                        words_out.append((val, conf))
        out.append(words_out)

    # Defensive: if mismatch, pad
    if len(out) != len(img_paths):
        # keep alignment stable
        fixed = []
        for i in range(len(img_paths)):
            fixed.append(out[i] if i < len(out) else [])
        return fixed

    return out


# -----------------------------
# MAIN
# -----------------------------
def main() -> None:
    if not CROPS_ROOT.exists():
        raise FileNotFoundError(f"Missing crops root: {CROPS_ROOT}")

    MISLABELED_ROOT.mkdir(parents=True, exist_ok=True)
    TRASH_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = ocr_predictor(
        det_arch=DET_ARCH,
        reco_arch=RECO_ARCH,
        pretrained=True,
        assume_straight_pages=True,
    ).to(device)

    # Gather crop files under class folders (exclude Mislabeled)
    crop_files: List[Tuple[Path, str, str, str]] = []
    for class_dir in CROPS_ROOT.iterdir():
        if not class_dir.is_dir():
            continue
        if class_dir.name.lower() == "mislabeled":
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
    print(f"Device: {device} | Batch size: {BATCH_SIZE}")

    # CSV log: log ALL copies we make (mislabeled + trash)
    log_rows: List[dict] = []
    copied_mismatched = 0
    copied_trash = 0

    # Batch OCR loop
    for batch in tqdm(list(iter_batches(crop_files, BATCH_SIZE)), desc="OCR batches", unit="batch"):
        img_paths = [t[0] for t in batch]

        try:
            words_per_img = ocr_words_doctr_batched(predictor, img_paths)
        except Exception:
            # If the whole batch fails, fall back to empty results (trash logic will catch)
            words_per_img = [[] for _ in img_paths]

        for (img_path, true_rank, true_suit, true_class), words in zip(batch, words_per_img):
            pred_rank, pred_conf, ranked_ranks, reason = choose_rank_from_words(words)

            # Trash if no usable rank or ambiguous
            if pred_rank is None:
                dest_dir = TRASH_DIR
                dest_dir.mkdir(parents=True, exist_ok=True)

                dest_name = safe_filename(f"{img_path.parent.name}__{img_path.name}")
                dest_path = dest_dir / dest_name

                # COPY (not move)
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

            # Copy mismatches to Mislabeled/<pred_rank><true_suit>/
            if pred_rank != true_rank:
                dest_class = f"{pred_rank}{true_suit}".upper()
                dest_dir = MISLABELED_ROOT / dest_class
                dest_dir.mkdir(parents=True, exist_ok=True)

                dest_name = safe_filename(f"{img_path.parent.name}__{img_path.name}")
                dest_path = dest_dir / dest_name

                # COPY (not move)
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

            # If match: do nothing

    # Write CSV log (all copies)
    MISLABELED_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "decision", "reason", "true_class", "pred_rank", "pred_conf",
            "rank_candidates", "src_path", "dest_path"
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in log_rows:
            w.writerow(row)

    print("\nDone.")
    print(f"Mislabeled root: {MISLABELED_ROOT}")
    print(f"Trash dir: {TRASH_DIR}")
    print(f"Log CSV: {LOG_CSV}")
    print(f"Copied rank mismatches: {copied_mismatched}")
    print(f"Copied to trash (no/ambiguous rank): {copied_trash}")
    print("NOTE: Files are COPIED (shutil.copy2), originals are left in place.")


if __name__ == "__main__":
    main()
