"""Skrip pelatihan ulang model Ensemble klasik (Soft Voting) dengan fitur pair-matching & augmentasi kamera."""

from __future__ import annotations

import argparse
import io
import os
import re
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.features import extract_comprehensive_features

ROOT_DIR = Path(__file__).resolve().parent
LOCAL_DATA_DIR = ROOT_DIR / "citra"
FALLBACK_DATA_DIR = Path("/mnt/OS/Users/OKAN/OneDrive/Dokumen/PSD/materi/citra")
DEFAULT_DATA_DIR = LOCAL_DATA_DIR if LOCAL_DATA_DIR.exists() else FALLBACK_DATA_DIR
MODEL_OUTPUT_PATH = ROOT_DIR / "models" / "model_klasifikasi_citra.pkl"


def _collect_deduplicated_images(data_dir: Path) -> list[tuple[str, str, Path]]:
    """Mengumpulkan citra rapi & berantakan tanpa duplikat .heic/.jpg yang identik."""
    entries: list[tuple[str, str, Path]] = []
    for label in ("berantakan", "rapi"):
        folder = data_dir / label
        if not folder.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {folder}")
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
    """Mengambil ID grup lokasi (mis. '24-003', 'drv_k1', 'kosong') agar split CV bebas data leakage."""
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


def generate_camera_augmentations(img_pil: Image.Image, seed: int) -> list[Image.Image]:
    """Menghasilkan variasi kamera bergerak: flip, zoom-out, tilt gelap+blur, tilt terang+JPEG."""
    arr = np.array(img_pil)
    h, w = arr.shape[:2]

    # 1. Horizontal flip
    aug_flip = ImageOps.mirror(img_pil)

    # 2. Simulasi jarak kamera lebih jauh (zoom-out 72% dengan refleksi lantai halus)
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

    # 3. Perspektif miring kiri + kondisi agak gelap & blur ringan
    rng = np.random.RandomState(seed)
    dx, dy = w * 0.06, h * 0.06
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_dark = np.float32([[dx, dy], [w - dx, 0], [w, h - dy], [0, h]])
    m_dark = cv2.getPerspectiveTransform(src, dst_dark)
    warped_dark = cv2.warpPerspective(arr, m_dark, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    alpha_d = rng.uniform(0.58, 0.78)
    warped_dark = np.clip(warped_dark.astype(np.float32) * alpha_d, 0, 255).astype(np.uint8)
    warped_dark = cv2.GaussianBlur(warped_dark, (3, 3), 0)
    aug_dark_tilt = Image.fromarray(warped_dark)

    # 4. Perspektif miring kanan + terang & kompresi JPEG webcam
    dst_bright = np.float32([[0, 0], [w, dy], [w - dx, h], [dx, h - dy]])
    m_bright = cv2.getPerspectiveTransform(src, dst_bright)
    warped_bright = cv2.warpPerspective(arr, m_bright, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    alpha_b = rng.uniform(1.08, 1.25)
    beta_b = rng.uniform(8.0, 20.0)
    warped_bright = np.clip(warped_bright.astype(np.float32) * alpha_b + beta_b, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(warped_bright).save(buf, format="JPEG", quality=72)
    buf.seek(0)
    aug_bright_tilt = Image.open(buf).convert("RGB")

    return [aug_flip, aug_zoom, aug_dark_tilt, aug_bright_tilt]


def build_ensemble_model() -> VotingClassifier:
    """Membangun Ensemble Soft Voting (ExtraTrees + RandomForest + SVM RBF + GradientBoosting)."""
    return VotingClassifier(
        estimators=[
            (
                "et",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            ExtraTreesClassifier(
                                n_estimators=300, max_depth=8, random_state=42
                            ),
                        ),
                    ]
                ),
            ),
            (
                "rf",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=200,
                                max_depth=8,
                                min_samples_split=3,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "svm",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            CalibratedClassifierCV(
                                SVC(
                                    kernel="rbf",
                                    C=3.0,
                                    gamma="scale",
                                    random_state=42,
                                ),
                                ensemble=False,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "gb",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            GradientBoostingClassifier(
                                n_estimators=120,
                                learning_rate=0.07,
                                max_depth=3,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        voting="soft",
    )


def train_and_evaluate(data_dir: Path, sync_dirs: list[Path] | None = None) -> dict[str, object]:
    """Mengekstrak fitur, mengevaluasi 5-Fold GroupKFold (+ augmentasi kamera di train), dan melatih model final."""
    items = _collect_deduplicated_images(data_dir)
    print(f"Total citra bersih (setelah dedup .heic/.jpg): {len(items)}")

    orig_records: list[dict[str, object]] = []
    aug_records_by_idx: list[list[dict[str, object]]] = []
    for idx, (label, filename, fpath) in enumerate(items):
        img = ImageOps.exif_transpose(Image.open(fpath)).convert("RGB")
        grp = _extract_group_id(filename)

        feats_orig, _ = extract_comprehensive_features(img, include_visuals=False)
        orig_records.append(
            {"filename": filename, "label": label, "group": grp, **feats_orig}
        )

        aug_list: list[dict[str, object]] = []
        for aug_img in generate_camera_augmentations(img, seed=42 + idx):
            feats_aug, _ = extract_comprehensive_features(aug_img, include_visuals=False)
            aug_list.append({"label": label, **feats_aug})
        aug_records_by_idx.append(aug_list)

    df_orig = pd.DataFrame(orig_records)
    feature_cols = [
        c for c in df_orig.columns if c not in ("filename", "label", "group")
    ]

    gkf = GroupKFold(n_splits=5)
    y_true_all: list[str] = []
    y_pred_all: list[str] = []
    y_prob_rapi_all: list[float] = []
    fold_accs: list[float] = []
    base_preds: dict[str, list[str]] = {k: [] for k in ("et", "rf", "svm", "gb")}

    for tr_idx, te_idx in gkf.split(
        df_orig[feature_cols], df_orig["label"], df_orig["group"]
    ):
        aug_rows = [row for i in tr_idx for row in aug_records_by_idx[i]]
        df_aug_tr = pd.DataFrame(aug_rows)

        X_tr = pd.concat(
            [df_orig.iloc[tr_idx][feature_cols], df_aug_tr[feature_cols]],
            ignore_index=True,
        )
        y_tr = pd.concat(
            [df_orig.iloc[tr_idx]["label"], df_aug_tr["label"]],
            ignore_index=True,
        )
        X_te = df_orig.iloc[te_idx][feature_cols]
        y_te = df_orig.iloc[te_idx]["label"]

        model = build_ensemble_model()
        model.fit(X_tr, y_tr)

        preds = model.predict(X_te)
        probs = model.predict_proba(X_te)
        rapi_idx = list(model.classes_).index("rapi")

        fold_accs.append(float(accuracy_score(y_te, preds)))
        y_true_all.extend(y_te.tolist())
        y_pred_all.extend(preds.tolist())
        y_prob_rapi_all.extend(probs[:, rapi_idx].tolist())

        le = model.le_
        for est_key, est_pipe in model.named_estimators_.items():
            est_raw_pred = est_pipe.predict(X_te)
            est_labels = le.inverse_transform(est_raw_pred)
            base_preds[est_key].extend(est_labels.tolist())

    cv_mean = float(np.mean(fold_accs) * 100.0)
    cv_std = float(np.std(fold_accs) * 100.0)
    overall_acc = float(accuracy_score(y_true_all, y_pred_all) * 100.0)
    prec = float(precision_score(y_true_all, y_pred_all, pos_label="rapi") * 100.0)
    rec = float(recall_score(y_true_all, y_pred_all, pos_label="rapi") * 100.0)
    f1 = float(f1_score(y_true_all, y_pred_all, pos_label="rapi"))
    auc = float(
        roc_auc_score([1 if y == "rapi" else 0 for y in y_true_all], y_prob_rapi_all)
    )
    base_accs = {
        k: round(float(accuracy_score(y_true_all, preds) * 100.0), 2)
        for k, preds in base_preds.items()
    }

    print(f"5-Fold GroupKFold Accuracy : {cv_mean:.2f}% (+/- {cv_std:.2f}%)")
    print(f"OOF Overall Accuracy       : {overall_acc:.2f}%")
    print(f"OOF Precision (rapi)       : {prec:.2f}%")
    print(f"OOF Recall (rapi)          : {rec:.2f}%")
    print(f"OOF F1-Score               : {f1:.4f}")
    print(f"OOF ROC-AUC                : {auc:.4f}")
    print(f"Base Estimator OOF Acc     : {base_accs}")

    all_aug_rows = [row for lst in aug_records_by_idx for row in lst]
    df_aug_all = pd.DataFrame(all_aug_rows)
    X_full = pd.concat([df_orig[feature_cols], df_aug_all[feature_cols]], ignore_index=True)
    y_full = pd.concat([df_orig["label"], df_aug_all["label"]], ignore_index=True)

    final_model = build_ensemble_model()
    final_model.fit(X_full, y_full)

    metrics = {
        "cv_accuracy": f"{cv_mean:.2f}% (+/- {cv_std:.2f}%)",
        "test_accuracy": f"{overall_acc:.2f}%",
        "precision": f"{prec:.2f}%",
        "recall": f"{rec:.2f}%",
        "f1_score": f"{f1:.4f}",
        "roc_auc": f"{auc:.4f}",
        "base_accuracies": base_accs,
        "feature_count": len(feature_cols),
        "clean_samples": len(df_orig),
        "augmented_samples": len(X_full),
    }

    artifact = {
        "model": final_model,
        "model_name": "Ensemble (Soft Voting)",
        "feature_cols": feature_cols,
        "classes": ["berantakan", "rapi"],
        "training_samples": len(X_full),
        "test_samples": len(df_orig),
        "metrics": metrics,
    }

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_OUTPUT_PATH)
    print(f"Model tersimpan di: {MODEL_OUTPUT_PATH} (train_samples={len(X_full)}, features={len(feature_cols)})")

    if sync_dirs:
        for target_dir in sync_dirs:
            if target_dir.exists():
                csv_out = target_dir / "dataset_fitur_citra.csv"
                pkl_out = target_dir / "model_klasifikasi_citra.pkl"
                df_orig.drop(columns=["group"]).to_csv(csv_out, index=False)
                joblib.dump(artifact, pkl_out)
                print(f"Disinkronkan ke: {csv_out} & {pkl_out}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latih ulang model klasik PSD dengan fitur pair-matching & augmentasi kamera."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Direktori dataset citra (berisi folder rapi/ dan berantakan/).",
    )
    parser.add_argument(
        "--sync-source",
        action="store_true",
        help="Sinkronkan CSV & PKL ke citra/ lokal dan folder sumber OneDrive jika ada.",
    )
    args = parser.parse_args()
    sync_targets: list[Path] = []
    if args.sync_source:
        sync_targets.append(args.data_dir)
        if FALLBACK_DATA_DIR.exists() and FALLBACK_DATA_DIR.resolve() != args.data_dir.resolve():
            sync_targets.append(FALLBACK_DATA_DIR)
    train_and_evaluate(args.data_dir, sync_dirs=sync_targets)


if __name__ == "__main__":
    main()
