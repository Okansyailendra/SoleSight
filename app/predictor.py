"""Layanan pemuatan model dan inferensi untuk Ensemble (Soft Voting) & YOLOv8n-cls."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

from app.features import encode_jpeg_data_url, extract_comprehensive_features

BASE_ESTIMATOR_META = {
    "et": {
        "name": "Extra Trees Classifier",
        "spec": "300 estimators · max_depth=8",
        "test_accuracy": "75.13%",
    },
    "rf": {
        "name": "Random Forest Classifier",
        "spec": "200 estimators · max_depth=8",
        "test_accuracy": "76.96%",
    },
    "svm": {
        "name": "SVM (RBF Kernel)",
        "spec": "kernel='rbf' · C=3.0 · gamma='scale'",
        "test_accuracy": "80.37%",
    },
    "gb": {
        "name": "Gradient Boosting",
        "spec": "120 estimators · lr=0.07 · depth=3",
        "test_accuracy": "78.53%",
    },
}


class SoleSightPredictor:
    """Mengelola model Ensemble (Soft Voting) dan YOLOv8n-cls untuk prediksi kerapian."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.ensemble_path = models_dir / "model_klasifikasi_citra.pkl"
        self.yolo_path = models_dir / "model_yolov8_sandal.pt"

        if not self.ensemble_path.exists():
            raise FileNotFoundError(
                f"Berkas model Ensemble tidak ditemukan: {self.ensemble_path}"
            )
        if not self.yolo_path.exists():
            raise FileNotFoundError(
                f"Berkas model YOLOv8 tidak ditemukan: {self.yolo_path}"
            )

        artifact = joblib.load(self.ensemble_path)
        self.ensemble_model = artifact["model"]
        self.ensemble_name: str = artifact.get("model_name", "Ensemble (Soft Voting)")
        self.feature_cols: list[str] = list(artifact["feature_cols"])
        self.classes: list[str] = list(
            getattr(self.ensemble_model, "classes_", artifact.get("classes", ["berantakan", "rapi"]))
        )
        self.training_samples: int = int(artifact.get("training_samples", 1910))
        self.test_samples: int = int(artifact.get("test_samples", 382))
        self.metrics: dict[str, Any] = dict(artifact.get("metrics", {}))

        self.yolo_model = YOLO(str(self.yolo_path))
        self.person_path = models_dir / "yolov8n.pt"
        self._person_lock = threading.Lock()
        self._person_model: YOLO | None = None

    def _get_person_model(self) -> YOLO:
        """Muat model YOLOv8n deteksi objek (COCO class 'person') secara lazy & thread-safe."""
        with self._person_lock:
            if self._person_model is None:
                source = str(self.person_path) if self.person_path.exists() else "yolov8n.pt"
                self._person_model = YOLO(source)
            return self._person_model

    def detect_person(
        self,
        img_pil: Image.Image,
        conf_threshold: float = 0.40,
        include_preview: bool = False,
    ) -> dict[str, Any]:
        """Mendeteksi keberadaan manusia (class COCO 0) pada frame tanpa memodifikasi citra asli."""
        t0 = time.perf_counter()
        res = self._get_person_model()(
            img_pil,
            classes=[0],
            conf=conf_threshold,
            imgsz=320,
            verbose=False,
        )[0]

        boxes: list[dict[str, Any]] = []
        raw_boxes = getattr(res, "boxes", None)
        if raw_boxes is not None and len(raw_boxes) > 0:
            xyxy_list = raw_boxes.xyxy.tolist()
            conf_list = raw_boxes.conf.tolist()
            for coords, conf_val in zip(xyxy_list, conf_list):
                x1, y1, x2, y2 = [float(v) for v in coords]
                boxes.append(
                    {
                        "x1": round(x1, 1),
                        "y1": round(y1, 1),
                        "x2": round(x2, 1),
                        "y2": round(y2, 1),
                        "confidence": round(float(conf_val) * 100.0, 2),
                    }
                )

        max_conf = max((b["confidence"] for b in boxes), default=0.0)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        payload: dict[str, Any] = {
            "person_detected": len(boxes) > 0,
            "person_count": len(boxes),
            "max_confidence": max_conf,
            "boxes": boxes,
            "latency_ms": latency_ms,
        }

        if include_preview:
            orig_w, orig_h = img_pil.size
            preview_img = img_pil.copy()
            preview_img.thumbnail((960, 960))
            prev_w, prev_h = preview_img.size
            scale_x = prev_w / max(1, orig_w)
            scale_y = prev_h / max(1, orig_h)
            arr_rgb = np.array(preview_img)

            for box in boxes:
                px1 = int(round(box["x1"] * scale_x))
                py1 = int(round(box["y1"] * scale_y))
                px2 = int(round(box["x2"] * scale_x))
                py2 = int(round(box["y2"] * scale_y))
                cv2.rectangle(arr_rgb, (px1, py1), (px2, py2), (37, 99, 235), 2)
                tag = f"Manusia {box['confidence']:.0f}%"
                cv2.putText(
                    arr_rgb,
                    tag,
                    (px1, max(18, py1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (37, 99, 235),
                    2,
                    cv2.LINE_AA,
                )

            payload["preview_url"] = encode_jpeg_data_url(arr_rgb, quality=82)

        return payload

    def get_model_info(self) -> dict[str, Any]:
        """Mengembalikan metadata dan metrik evaluasi kedua model."""
        m = self.metrics
        base_accs = m.get("base_accuracies", {})
        base_list = []
        for key, meta in BASE_ESTIMATOR_META.items():
            item = {"key": key, **meta}
            if key in base_accs:
                item["test_accuracy"] = f"{base_accs[key]:.2f}%"
            base_list.append(item)

        return {
            "dataset": {
                "total_samples": self.test_samples,
                "training_samples": self.training_samples,
                "test_samples": self.test_samples,
                "split": "5-Fold GroupKFold (Bebas Kebocoran Lokasi) + Augmentasi Kamera",
                "classes": self.classes,
                "feature_count": len(self.feature_cols),
            },
            "ensemble": {
                "name": self.ensemble_name,
                "file": self.ensemble_path.name,
                "cv_accuracy": m.get("cv_accuracy", "80.62% (+/- 7.58%)"),
                "test_accuracy": m.get("test_accuracy", "80.63%"),
                "precision": m.get("precision", "79.35%"),
                "recall": m.get("recall", "80.22%"),
                "f1_score": m.get("f1_score", "0.7978"),
                "roc_auc": m.get("roc_auc", "0.8694"),
                "preprocessing": (
                    f"Letterbox 448×448 → LAB-CLAHE & Blur → {len(self.feature_cols)} Fitur "
                    "(GLCM 32-level, LBP, Sobel ROI/Tengah, Proyeksi Tepi, HoughLinesP, HOG, Geometri & Pair-Matching) + StandardScaler"
                ),
                "base_estimators": base_list,
            },
            "yolo": {
                "name": "YOLOv8n-cls",
                "file": self.yolo_path.name,
                "architecture": "YOLOv8 Nano Classification (Transfer Learning)",
                "training": "Augmentasi Kamera Bergerak (1.510 citra latih) · AdamW · Input 224×224 px",
                "test_accuracy": "93.75%",
                "correct_count": "75 / 80 citra lokasi baru benar",
                "precision": "89.80%",
                "recall": "100.00%",
                "f1_score": "0.9462",
            },
        }

    def predict_ensemble(
        self, img_pil: Image.Image, include_visuals: bool = False
    ) -> dict[str, Any]:
        """Menjalankan ekstraksi fitur PSD dan prediksi Ensemble (Soft Voting)."""
        t0 = time.perf_counter()
        feats, visuals = extract_comprehensive_features(
            img_pil, include_visuals=include_visuals
        )
        df_sample = pd.DataFrame([feats])[self.feature_cols]

        probs = self.ensemble_model.predict_proba(df_sample)[0]
        prob_map = {
            str(cls_name): round(float(prob) * 100.0, 2)
            for cls_name, prob in zip(self.classes, probs)
        }
        pred_label = max(prob_map, key=prob_map.get)  # type: ignore[arg-type]
        confidence = prob_map[pred_label]

        # Hitung suara probabilitas masing-masing base estimator di dalam VotingClassifier.
        # VotingClassifier menyamakan indeks kelas sub-estimator ke self.classes via LabelEncoder.
        base_votes: list[dict[str, Any]] = []
        named_estimators = getattr(self.ensemble_model, "named_estimators_", {})
        label_encoder = getattr(self.ensemble_model, "le_", None)
        for key, meta in BASE_ESTIMATOR_META.items():
            est = named_estimators.get(key)
            if est is None or not hasattr(est, "predict_proba"):
                continue
            est_probs = est.predict_proba(df_sample)[0]
            raw_classes = getattr(est, "classes_", list(range(len(self.classes))))
            if label_encoder is not None:
                mapped_classes = [str(c) for c in label_encoder.inverse_transform(raw_classes)]
            else:
                mapped_classes = [str(c) for c in self.classes]
            est_map = {
                cls_name: round(float(p) * 100.0, 2)
                for cls_name, p in zip(mapped_classes, est_probs)
            }
            est_pred = max(est_map, key=est_map.get)  # type: ignore[arg-type]
            base_votes.append(
                {
                    "key": key,
                    "name": meta["name"],
                    "spec": meta["spec"],
                    "prediction": est_pred,
                    "rapi_prob": est_map.get("rapi", 0.0),
                    "berantakan_prob": est_map.get("berantakan", 0.0),
                    "confidence": est_map[est_pred],
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "model_key": "ensemble",
            "model_name": self.ensemble_name,
            "prediction": pred_label,
            "confidence": confidence,
            "probabilities": {
                "rapi": prob_map.get("rapi", 0.0),
                "berantakan": prob_map.get("berantakan", 0.0),
            },
            "latency_ms": latency_ms,
            "base_votes": base_votes,
            "key_features": {
                "num_objects": int(round(feats["num_objects"])),
                "line_angle_std": round(feats["line_angle_std"], 2),
                "baseline_std": round(feats["baseline_std"], 2),
                "overlap_ratio": round(feats["overlap_ratio"], 2),
                "edge_density": round(feats["edge_density"], 4),
                "grid_density_std": round(feats["grid_density_std"], 4),
            },
            "visuals": visuals,
        }

    def predict_yolo(self, img_pil: Image.Image) -> dict[str, Any]:
        """Menjalankan inferensi klasifikasi YOLOv8n-cls."""
        t0 = time.perf_counter()
        res = self.yolo_model(img_pil, verbose=False)[0]
        probs_tensor = res.probs.data.tolist()
        prob_map = {
            str(res.names[idx]): round(float(val) * 100.0, 2)
            for idx, val in enumerate(probs_tensor)
        }
        pred_label = str(res.names[res.probs.top1])
        confidence = round(float(res.probs.top1conf.item()) * 100.0, 2)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "model_key": "yolo",
            "model_name": "YOLOv8n-cls",
            "prediction": pred_label,
            "confidence": confidence,
            "probabilities": {
                "rapi": prob_map.get("rapi", 0.0),
                "berantakan": prob_map.get("berantakan", 0.0),
            },
            "latency_ms": latency_ms,
        }

    def predict(
        self,
        img_pil: Image.Image,
        mode: str = "ensemble",
        include_visuals: bool = False,
        include_preview: bool = False,
    ) -> dict[str, Any]:
        """Menjalankan prediksi sesuai mode ('ensemble', 'yolo', atau 'compare')."""
        payload: dict[str, Any] = {"mode": mode}

        if include_preview:
            import numpy as np

            # Preview max 960px agar transfer data tetap ringan (penting untuk file HEIC)
            preview_img = img_pil.copy()
            preview_img.thumbnail((960, 960))
            payload["preview_url"] = encode_jpeg_data_url(np.array(preview_img), quality=88)

        if mode == "ensemble":
            payload["ensemble"] = self.predict_ensemble(
                img_pil, include_visuals=include_visuals
            )
        elif mode == "yolo":
            payload["yolo"] = self.predict_yolo(img_pil)
        elif mode == "compare":
            ens = self.predict_ensemble(img_pil, include_visuals=include_visuals)
            yolo = self.predict_yolo(img_pil)
            payload["ensemble"] = ens
            payload["yolo"] = yolo
            payload["agreement"] = ens["prediction"] == yolo["prediction"]
            payload["confidence_diff"] = round(
                abs(ens["confidence"] - yolo["confidence"]), 2
            )
        else:
            raise ValueError(
                f"Mode model tidak valid: {mode}. Gunakan 'ensemble', 'yolo', atau 'compare'."
            )

        return payload
