"""Pelatihan ulang YOLOv8n-cls dengan split bebas kebocoran lokasi (GroupShuffleSplit) & augmentasi kamera bergerak."""

from __future__ import annotations

import io
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import pillow_heif
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from ultralytics import YOLO

pillow_heif.register_heif_opener()

SCRIPT_DIR = Path(__file__).resolve().parent
FALLBACK_DIR = Path("/mnt/OS/Users/OKAN/OneDrive/Dokumen/PSD/materi/citra")
BASE_DIR = SCRIPT_DIR if (SCRIPT_DIR / "rapi").exists() else FALLBACK_DIR
ROOT_MODELS_DIR = SCRIPT_DIR.parent / "models"
YOLO_DATASET_DIR = Path("/tmp/yolo_sandal_dataset")
YOLO_PROJECT_DIR = Path("/tmp/yolo_train")


def _collect_deduplicated_images(data_dir: Path) -> list[tuple[str, str, Path]]:
    entries: list[tuple[str, str, Path]] = []
    for label in ("berantakan", "rapi"):
        folder = data_dir / label
        for fn in sorted(os.listdir(folder)):
            fpath = folder / fn
            if fpath.is_file():
                entries.append((label, fn, fpath))

    non_heic_stems = {
        (lbl, os.path.splitext(fn)[0].lower())
        for lbl, fn, _ in entries
        if os.path.splitext(fn)[1].lower() != ".heic"
    }
    dedup: list[tuple[str, str, Path]] = []
    for lbl, fn, fpath in entries:
        stem, ext = os.path.splitext(fn)
        if ext.lower() == ".heic" and (lbl, stem.lower()) in non_heic_stems:
            continue
        dedup.append((lbl, fn, fpath))
    return dedup


def _extract_group_id(filename: str) -> str:
    match = re.match(r"^(\d+-\d+)", filename)
    if match:
        return match.group(1)
    drv_match = re.match(r"^(drv_k\d+)_", filename)
    if drv_match:
        return drv_match.group(1)
    if filename.startswith("IMG_20261106"):
        return "drv_k5"
    if filename.startswith("IMG_20261107"):
        return "drv_k2"
    if filename.startswith("IMG_20261108"):
        return "drv_k6"
    if filename.startswith("kosong"):
        return "kosong"
    return filename


def _generate_camera_augmentations(img_pil: Image.Image, seed: int) -> list[tuple[str, Image.Image]]:
    arr = np.array(img_pil)
    h, w = arr.shape[:2]

    aug_flip = ImageOps.mirror(img_pil)

    scale = 0.72
    nw, nh = max(16, int(w * scale)), max(16, int(h * scale))
    small = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    top = (h - nh) // 2
    bottom = h - nh - top
    left = (w - nw) // 2
    right = w - nw - left
    aug_zoom = Image.fromarray(
        cv2.copyMakeBorder(small, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    )

    rng = np.random.RandomState(seed)
    dx, dy = w * 0.06, h * 0.06
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])

    dst_dark = np.float32([[dx, dy], [w - dx, 0], [w, h - dy], [0, h]])
    warped_dark = cv2.warpPerspective(arr, cv2.getPerspectiveTransform(src, dst_dark), (w, h), borderMode=cv2.BORDER_REFLECT_101)
    warped_dark = np.clip(warped_dark.astype(np.float32) * rng.uniform(0.58, 0.78), 0, 255).astype(np.uint8)
    warped_dark = cv2.GaussianBlur(warped_dark, (3, 3), 0)
    aug_dark = Image.fromarray(warped_dark)

    dst_bright = np.float32([[0, 0], [w, dy], [w - dx, h], [dx, h - dy]])
    warped_bright = cv2.warpPerspective(arr, cv2.getPerspectiveTransform(src, dst_bright), (w, h), borderMode=cv2.BORDER_REFLECT_101)
    warped_bright = np.clip(warped_bright.astype(np.float32) * rng.uniform(1.08, 1.25) + rng.uniform(8.0, 20.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(warped_bright).save(buf, format="JPEG", quality=72)
    buf.seek(0)
    aug_bright = Image.open(buf).convert("RGB")

    return [
        ("flip", aug_flip),
        ("zoom", aug_zoom),
        ("dark_tilt", aug_dark),
        ("bright_tilt", aug_bright),
    ]


def main() -> None:
    items = _collect_deduplicated_images(BASE_DIR)
    labels = [it[0] for it in items]
    groups = [_extract_group_id(it[1]) for it in items]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, val_idx = next(gss.split(items, labels, groups))

    if YOLO_DATASET_DIR.exists():
        shutil.rmtree(YOLO_DATASET_DIR)

    train_count = 0
    val_count = 0

    for idx in tr_idx:
        lbl, fname, fpath = items[idx]
        stem = os.path.splitext(fname)[0]
        dst_dir = YOLO_DATASET_DIR / "train" / lbl
        dst_dir.mkdir(parents=True, exist_ok=True)

        img = ImageOps.exif_transpose(Image.open(fpath)).convert("RGB")
        img.save(dst_dir / f"{idx:03d}_{stem}_orig.jpg", quality=92)
        train_count += 1
        for tag, aug_img in _generate_camera_augmentations(img, seed=42 + idx):
            aug_img.save(dst_dir / f"{idx:03d}_{stem}_{tag}.jpg", quality=90)
            train_count += 1

    val_records: list[tuple[str, Path]] = []
    for idx in val_idx:
        lbl, fname, fpath = items[idx]
        stem = os.path.splitext(fname)[0]
        dst_dir = YOLO_DATASET_DIR / "val" / lbl
        dst_dir.mkdir(parents=True, exist_ok=True)

        out_path = dst_dir / f"{idx:03d}_{stem}.jpg"
        img = ImageOps.exif_transpose(Image.open(fpath)).convert("RGB")
        img.save(out_path, quality=95)
        val_records.append((lbl, out_path))
        val_count += 1

    print(
        f"Dataset YOLO siap (GroupShuffleSplit): train={train_count} citra (dari {len(tr_idx)} asli), "
        f"val={val_count} citra ({len({groups[i] for i in val_idx})} grup lokasi baru)"
    )

    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=str(YOLO_DATASET_DIR),
        epochs=35,
        patience=10,
        imgsz=224,
        batch=16,
        optimizer="AdamW",
        device="cpu",
        degrees=12.0,
        translate=0.12,
        scale=0.35,
        perspective=0.0005,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.45,
        fliplr=0.5,
        erasing=0.15,
        project=str(YOLO_PROJECT_DIR),
        name="sandal_cls_v2",
        exist_ok=True,
        verbose=False,
    )

    best_weight = YOLO_PROJECT_DIR / "sandal_cls_v2" / "weights" / "best.pt"
    if not best_weight.exists():
        raise FileNotFoundError(f"Bobot terbaik tidak ditemukan: {best_weight}")

    eval_model = YOLO(str(best_weight))
    y_true, y_pred = [], []
    for lbl, vpath in val_records:
        res = eval_model(Image.open(vpath).convert("RGB"), verbose=False)[0]
        y_true.append(lbl)
        y_pred.append(str(res.names[res.probs.top1]))

    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, pos_label="rapi") * 100.0
    rec = recall_score(y_true, y_pred, pos_label="rapi") * 100.0
    f1 = f1_score(y_true, y_pred, pos_label="rapi")
    correct_n = sum(t == p for t, p in zip(y_true, y_pred))

    print(
        f"Evaluasi YOLOv8n-cls (Unseen Groups Val {len(val_records)} citra): "
        f"Acc={acc:.2f}% ({correct_n}/{len(val_records)}), Prec={prec:.2f}%, Rec={rec:.2f}%, F1={f1:.4f}"
    )

    targets = [BASE_DIR / "model_yolov8_sandal.pt"]
    if ROOT_MODELS_DIR.exists():
        targets.append(ROOT_MODELS_DIR / "model_yolov8_sandal.pt")
    if FALLBACK_DIR.exists() and FALLBACK_DIR.resolve() != BASE_DIR.resolve():
        targets.append(FALLBACK_DIR / "model_yolov8_sandal.pt")

    for tgt in targets:
        shutil.copy2(best_weight, tgt)
        print(f"Bobot YOLO disalin ke: {tgt}")


if __name__ == "__main__":
    main()
