"""Skrip pelatihan ulang model Ensemble klasik (Soft Voting) dengan fitur tahan pencahayaan."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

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

DEFAULT_DATA_DIR = Path("/mnt/OS/Users/OKAN/OneDrive/Dokumen/PSD/materi/citra")
ROOT_DIR = Path(__file__).resolve().parent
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
    """Mengambil ID grup lokasi (mis. '24-003') agar split CV bebas data leakage."""
    match = re.match(r"^(\d+-\d+)", filename)
    return match.group(1) if match else filename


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


def train_and_evaluate(data_dir: Path, sync_source: bool = False) -> dict[str, object]:
    """Mengekstrak fitur, mengevaluasi 5-Fold GroupKFold, dan melatih model final."""
    items = _collect_deduplicated_images(data_dir)
    print(f"Total citra bersih (setelah dedup .heic/.jpg): {len(items)}")

    orig_records: list[dict[str, object]] = []
    flip_records: list[dict[str, object]] = []
    for label, filename, fpath in items:
        img = ImageOps.exif_transpose(Image.open(fpath)).convert("RGB")
        grp = _extract_group_id(filename)

        feats_orig, _ = extract_comprehensive_features(img, include_visuals=False)
        orig_records.append(
            {"filename": filename, "label": label, "group": grp, **feats_orig}
        )

        img_flipped = ImageOps.mirror(img)
        feats_flip, _ = extract_comprehensive_features(
            img_flipped, include_visuals=False
        )
        flip_records.append(
            {"filename": filename, "label": label, "group": grp, **feats_flip}
        )

    df_orig = pd.DataFrame(orig_records)
    df_flip = pd.DataFrame(flip_records)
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
        X_tr = pd.concat(
            [df_orig.iloc[tr_idx][feature_cols], df_flip.iloc[tr_idx][feature_cols]],
            ignore_index=True,
        )
        y_tr = pd.concat(
            [df_orig.iloc[tr_idx]["label"], df_orig.iloc[tr_idx]["label"]],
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

    # Latih model final pada seluruh dataset bersih + flip augmentation
    X_full = pd.concat(
        [df_orig[feature_cols], df_flip[feature_cols]], ignore_index=True
    )
    y_full = pd.concat([df_orig["label"], df_orig["label"]], ignore_index=True)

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
    print(f"Model tersimpan di: {MODEL_OUTPUT_PATH}")

    if sync_source:
        src_csv = data_dir / "dataset_fitur_citra.csv"
        src_pkl = data_dir / "model_klasifikasi_citra.pkl"
        df_orig.drop(columns=["group"]).to_csv(src_csv, index=False)
        joblib.dump(artifact, src_pkl)
        print(f"Sumber disinkronkan ke: {src_csv} dan {src_pkl}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latih ulang model klasik PSD (Ensemble Soft Voting)."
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
        help="Ikut memperbarui dataset_fitur_citra.csv dan model_klasifikasi_citra.pkl di data-dir.",
    )
    args = parser.parse_args()
    train_and_evaluate(args.data_dir, sync_source=args.sync_source)


if __name__ == "__main__":
    main()
