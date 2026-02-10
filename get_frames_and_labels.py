import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
from pytubefix import YouTube
from tqdm import tqdm
from ultralytics import YOLO

# -----------------------------
# CONFIG
# -----------------------------
BASE_OUTPUT_ROOT = Path(r"D:/FoldersWithLabels/")  # root where each video folder will be created

VIDEO_JOBS = [
    # ("https://www.youtube.com/watch?v=_6jxP5KnoFY", "Triton 2025 100k final day 6jxP5KnoFY"),
    # ("https://www.youtube.com/watch?v=e5kSGV3ZP-U", "Triton Poker Series Jeju II 2025 100K plo e5kSGV3ZP-U"),
    # ("https://www.youtube.com/watch?v=dSoyiu3IjSE", "dSoyiu3IjSE 25K WSOP SUPER MAIN EVENT - DAY 1C"),
    # ("https://www.youtube.com/watch?v=yyrnxV_NG4g", "yyrnxV_NG4g Lodge live stream"),
    # ("https://www.youtube.com/watch?v=wwS6Qma7bk4", "wwS6Qma7bk4 APT CHampionshuip"),
    # ("https://www.youtube.com/watch?v=5haLiUuBxyA", "5haLiUuBxyA APT CHampionshuip"),
    # ("https://www.youtube.com/watch?v=JGLlDmUYeBM", "JGLlDmUYeBM RAndom PLO stream"),
    ("https://www.youtube.com/watch?v=n4lj5Tnqjh8", "n4lj5Tnqjh8 kings resort PLO hard"),
    ("https://www.youtube.com/watch?v=sCAJ2gnHP-Y", "sCAJ2gnHP-Y kings resort PLO hard"),
    ("https://www.youtube.com/watch?v=u0LwpOh7cZE", "u0LwpOh7cZE kings resort nlh"),
    ("https://www.youtube.com/watch?v=Zs8lSQXrqHk", "Zs8lSQXrqHk hustler"),
    ("https://www.youtube.com/watch?v=GyhvXTcC4EQ", "GyhvXTcC4EQ ballypokerlive"),
    ("https://www.youtube.com/watch?v=VbZ7rCzE5V8", "VbZ7rCzE5V8 bally poker live")
    
    

    
]

WEIGHTS_PATH = Path(r"C:\Users\dougl\Desktop\YoloV8Trial\Tighter_Crop_Grayed_Out_Finetuned_on_WPT_full_960_11s\weights\best.pt")

INTERVAL_SECONDS = 1

# Pseudo-labeling params
CONF = 0.5
IOU = 0.5
IMGSZ = 960
AGNOSTIC_NMS = True

# Time range (optional, ffmpeg-style strings "00:01:23")
START_TIME: Optional[str] = None
END_TIME: Optional[str] = None

# If False, skip frames with 0 detections entirely
KEEP_EMPTY = True

# If None, assumes ffmpeg is on PATH
FFMPEG_PATH: Optional[Path] = None

IMG_EXT = ".jpg"

# -----------------------------
# HELPERS
# -----------------------------
INVALID_CHARS = re.compile(r'[<>:"/\\|?*]')

def sanitize_folder_name(name: str) -> str:
    name = INVALID_CHARS.sub("_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name or "video"

def ensure_ffmpeg() -> str:
    if FFMPEG_PATH is not None:
        if not FFMPEG_PATH.exists():
            raise FileNotFoundError(f"FFMPEG_PATH not found: {FFMPEG_PATH}")
        return str(FFMPEG_PATH)

    # fallback: ./bin/ffmpeg(.exe) like your old script
    base_path = Path.cwd()
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    local = base_path / "bin" / exe
    if local.exists():
        return str(local)

    # final fallback: PATH
    return "ffmpeg"

def download_youtube_video(url: str, out_dir: Path) -> Path:
    """
    Downloads video-only stream into out_dir. Returns path to downloaded file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    pbar = None
    def on_progress(stream, chunk, bytes_remaining):
        nonlocal pbar
        if pbar is None:
            pbar = tqdm(total=stream.filesize, unit="B", unit_scale=True, desc="Downloading")
        pbar.update(len(chunk))
        if bytes_remaining == 0 and pbar is not None:
            pbar.close()
            pbar = None

    yt = YouTube(url, on_progress_callback=on_progress)

    # Prefer best mp4 video-only stream
    stream = (
        yt.streams.filter(only_video=True, file_extension="mp4")
        .order_by("resolution")
        .desc()
        .first()
        or yt.streams.filter(only_video=True).first()
    )
    if stream is None:
        raise RuntimeError("No suitable video stream found.")

    print(f"\nDownloading: {yt.title}")
    return Path(stream.download(output_path=str(out_dir)))

def extract_frames_ffmpeg(
    video_path: Path,
    images_dir: Path,
    interval_s: int,
    start_time: Optional[str],
    end_time: Optional[str],
) -> None:
    """
    Extract frames directly into images_dir as frame_000001.jpg etc.
    """
    images_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = ensure_ffmpeg()
    out_pattern = str(images_dir / f"frame_%06d{IMG_EXT}")

    cmd = [ffmpeg]

    if start_time is not None:
        cmd += ["-ss", start_time]

    cmd += ["-i", str(video_path)]

    if end_time is not None:
        cmd += ["-to", end_time]

    cmd += [
        "-vf", f"fps=1/{interval_s}",
        "-q:v", "2",
        out_pattern,
    ]

    subprocess.run(cmd, check=True)

def xyxy_to_yolo_norm(x1, y1, x2, y2, w_img, h_img) -> Tuple[float, float, float, float]:
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return (xc / w_img, yc / h_img, bw / w_img, bh / h_img)

def write_yolo_label_file(label_path: Path, class_ids, boxes_xyxy, img_w: int, img_h: int) -> None:
    lines = []
    for cid, (x1, y1, x2, y2) in zip(class_ids, boxes_xyxy):
        x, y, w, h = xyxy_to_yolo_norm(x1, y1, x2, y2, img_w, img_h)
        # clamp
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)
        w = min(max(w, 0.0), 1.0)
        h = min(max(h, 0.0), 1.0)
        lines.append(f"{int(cid)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    label_path.write_text("\n".join(lines), encoding="utf-8")

def pseudo_label_images_in_place(model: YOLO, images_dir: Path, labels_dir: Path) -> None:
    """
    For every image in images_dir, run YOLO and write a matching labels/<stem>.txt
    """
    labels_dir.mkdir(parents=True, exist_ok=True)
    img_paths = sorted(images_dir.glob(f"*{IMG_EXT}"))

    for img_path in tqdm(img_paths, desc=f"Labeling {images_dir.parent.name}"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        results = model.predict(
            source=str(img_path),
            conf=CONF,
            iou=IOU,
            imgsz=IMGSZ,
            agnostic_nms=AGNOSTIC_NMS,
            verbose=False,
        )
        r0 = results[0]
        boxes = r0.boxes

        if boxes is None or len(boxes) == 0:
            if not KEEP_EMPTY:
                # remove image if you don't want empty frames
                img_path.unlink(missing_ok=True)
                continue
            class_ids = []
            xyxy = []
        else:
            class_ids = boxes.cls.cpu().numpy().astype(int).tolist()
            xyxy = boxes.xyxy.cpu().numpy().tolist()
            xyxy = [[float(v) for v in b] for b in xyxy]

        label_path = labels_dir / f"{img_path.stem}.txt"
        write_yolo_label_file(label_path, class_ids, xyxy, w, h)

# -----------------------------
# MAIN
# -----------------------------
def main():
    BASE_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(WEIGHTS_PATH))

    for url, folder_title in VIDEO_JOBS:
        safe_name = sanitize_folder_name(folder_title)
        job_root = BASE_OUTPUT_ROOT / safe_name

        images_dir = job_root / "images"
        labels_dir = job_root / "labels"
        tmp_dir = job_root / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Processing job: {safe_name} ===")
        print(f"Output: {job_root}")

        # 1) Download video to tmp
        video_path = download_youtube_video(url, tmp_dir)

        try:
            # 2) Extract frames directly into images/
            extract_frames_ffmpeg(
                video_path=video_path,
                images_dir=images_dir,
                interval_s=INTERVAL_SECONDS,
                start_time=START_TIME,
                end_time=END_TIME,
            )

            # 3) Run YOLO on each extracted frame and write labels/
            pseudo_label_images_in_place(model, images_dir, labels_dir)

            print(f"Done: {safe_name}")
            print(f"  images: {images_dir}")
            print(f"  labels: {labels_dir}")

        finally:
            # cleanup: delete downloaded video + tmp folder
            if video_path.exists():
                video_path.unlink()
            # optional: remove tmp folder if empty
            try:
                tmp_dir.rmdir()
            except OSError:
                pass

if __name__ == "__main__":
    main()
