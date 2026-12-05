"""Ekstraksi fitur citra PSD tahan pencahayaan (tanpa bias warna) dan visualisasi untuk SoleSight."""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except ImportError:
    HAS_HEIF = False


def open_image_bytes(image_bytes: bytes) -> Image.Image:
    """Membuka bytes gambar (JPG, PNG, WEBP, HEIC) menjadi PIL RGB dengan orientasi EXIF benar."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def encode_jpeg_data_url(img_rgb: np.ndarray, quality: int = 86) -> str:
    """Mengonversi array RGB uint8 menjadi data URL JPEG."""
    pil_img = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def letterbox_resize(
    img_rgb: np.ndarray, target_size: tuple[int, int] = (448, 448)
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Melakukan penskalaan citra dengan mempertahankan rasio aspek asli (Letterbox Padding)."""
    h, w = img_rgb.shape[:2]
    tw, th = target_size
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    dx = (tw - nw) // 2
    dy = (th - nh) // 2
    canvas[dy : dy + nh, dx : dx + nw] = resized
    return canvas, (dx, dy, nw, nh)


def extract_glcm_features(gray_160: np.ndarray) -> dict[str, float]:
    """Mengekstrak 5 fitur tekstur Haralick dari GLCM terkuantisasi 32 level."""
    g32 = (gray_160 // 8).astype(np.uint8)
    glcm = graycomatrix(
        g32,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_norm = glcm / (np.sum(glcm) + 1e-12)
    return {
        "glcm_energy": float(np.mean(graycoprops(glcm, "energy"))),
        "glcm_entropy": float(-np.sum(glcm_norm * np.log2(glcm_norm + 1e-12))),
        "glcm_contrast": float(np.mean(graycoprops(glcm, "contrast"))),
        "glcm_corr": float(np.mean(graycoprops(glcm, "correlation"))),
        "glcm_homog": float(np.mean(graycoprops(glcm, "homogeneity"))),
    }


def _extract_orientation_stats(gray_img: np.ndarray, prefix: str) -> dict[str, float]:
    """Menghitung distribusi orientasi gradien Sobel (entropi, dominansi, dan rasio arah kardinal)."""
    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180
    strong_angles = ang[mag > np.percentile(mag, 80)]
    hist, _ = np.histogram(strong_angles, bins=18, range=(0, 180))
    hn = hist / (hist.sum() + 1e-9)
    # Bin 0,1 (~0°), 8,9,10 (~90°), dan 17 (~180°) merepresentasikan tepi sejajar sumbu kardinal
    cardinal = float(hn[0] + hn[1] + hn[8] + hn[9] + hn[10] + hn[17])
    return {
        f"{prefix}_ori_entropy": float(-np.sum(hn * np.log2(hn + 1e-9))),
        f"{prefix}_dom_angle_ratio": float(np.max(hn)),
        f"{prefix}_cardinal_ratio": cardinal,
        f"{prefix}_ori_std": float(np.std(hn)),
    }


def _build_edges_visual(
    img_rgb: np.ndarray,
    dx: int,
    dy: int,
    nw: int,
    nh: int,
    edges_roi: np.ndarray,
    lines: np.ndarray | None,
) -> str:
    """Membuat visualisasi Canny Edge + garis HoughLinesP pada kanvas letterbox 448x448."""
    vis = np.zeros_like(img_rgb)
    vis[:, :] = (10, 15, 30)
    roi_vis = vis[dy : dy + nh, dx : dx + nw]
    roi_vis[edges_roi > 0] = (56, 189, 248)

    if lines is not None:
        for entry in lines:
            coords = entry.flatten()
            if len(coords) == 4:
                x1, y1, x2, y2 = coords
                cv2.line(
                    roi_vis,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (52, 211, 153),
                    2,
                    lineType=cv2.LINE_AA,
                )

    cv2.rectangle(vis, (dx, dy), (dx + nw - 1, dy + nh - 1), (71, 85, 105), 1)
    return encode_jpeg_data_url(vis, quality=88)


def _build_contours_visual(
    img_rgb: np.ndarray,
    dx: int,
    dy: int,
    boxes: list[tuple[int, int, int, int]],
    min_rects: list[Any],
    y_baselines: list[float],
) -> str:
    """Membuat visualisasi kontur objek terdeteksi, orientasi kotak, dan garis baseline."""
    vis = (img_rgb.astype(np.float32) * 0.65).astype(np.uint8)

    for (x, y, w, h), mrect in zip(boxes, min_rects):
        px, py = dx + x, dy + y
        cv2.rectangle(vis, (px, py), (px + w, py + h), (16, 185, 129), 2)
        box_pts = cv2.boxPoints(mrect)
        box_pts[:, 0] += dx
        box_pts[:, 1] += dy
        cv2.polylines(
            vis,
            [np.int32(box_pts)],
            isClosed=True,
            color=(56, 189, 248),
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        cx = int(px + w / 2)
        cy = int(py + h / 2)
        cv2.circle(vis, (cx, cy), 4, (245, 158, 11), -1)

    for yb in y_baselines:
        y_line = int(dy + yb)
        cv2.line(
            vis,
            (dx, y_line),
            (img_rgb.shape[1] - dx, y_line),
            (251, 191, 36),
            1,
            lineType=cv2.LINE_AA,
        )

    return encode_jpeg_data_url(vis, quality=88)


def _compute_pair_features(
    boxes: list[tuple[int, int, int, int]],
    centroids: list[tuple[float, float]],
    box_angles: list[float],
) -> dict[str, float]:
    """Menghitung metrik berpasangan (sepasang berdekatan & sejajar) secara greedy."""
    n = len(boxes)
    if n < 2:
        return {
            "paired_ratio": 0.0,
            "pair_angle_diff_mean": 90.0,
            "pair_dist_cv": 1.0,
            "pair_size_sim_mean": 0.0,
        }

    diags = [float(np.hypot(b[2], b[3])) for b in boxes]
    areas = [max(1.0, float(b[2] * b[3])) for b in boxes]
    # Ambang jarak pasangan mengikuti skala ukuran objek terdeteksi
    max_pair_dist = max(70.0, 2.5 * float(np.median(diags)))

    candidates: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(
                np.hypot(
                    centroids[i][0] - centroids[j][0],
                    centroids[i][1] - centroids[j][1],
                )
            )
            candidates.append((d, i, j))
    candidates.sort()

    used: set[int] = set()
    matched_dists: list[float] = []
    angle_diffs: list[float] = []
    size_sims: list[float] = []
    for d, i, j in candidates:
        if i in used or j in used or d > max_pair_dist:
            continue
        used.add(i)
        used.add(j)
        matched_dists.append(d)
        da = abs(box_angles[i] - box_angles[j]) % 180.0
        angle_diffs.append(min(da, 180.0 - da))
        size_sims.append(min(areas[i], areas[j]) / max(areas[i], areas[j]))

    paired_ratio = float(len(used) / n)
    if not matched_dists:
        return {
            "paired_ratio": paired_ratio,
            "pair_angle_diff_mean": 90.0,
            "pair_dist_cv": 1.0,
            "pair_size_sim_mean": 0.0,
        }
    return {
        "paired_ratio": paired_ratio,
        "pair_angle_diff_mean": float(np.mean(angle_diffs)),
        "pair_dist_cv": float(np.std(matched_dists) / (np.mean(matched_dists) + 1e-6)),
        "pair_size_sim_mean": float(np.mean(size_sims)),
    }


def extract_comprehensive_features(
    img_pil: Image.Image, include_visuals: bool = False
) -> tuple[dict[str, float], dict[str, str]]:
    """Mengekstrak 40 fitur struktur/geometri PSD bebas bias warna dan opsional overlay visual."""
    img_raw = np.array(img_pil.convert("RGB"))
    img_rgb, (dx, dy, nw, nh) = letterbox_resize(img_raw, target_size=(448, 448))
    roi_rgb = img_rgb[dy : dy + nh, dx : dx + nw]

    # Normalisasi pencahayaan pada kanal L (LAB + CLAHE) dan blur ringan untuk menekan noise lantai
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_norm = clahe.apply(lab[:, :, 0])
    gray_blur = cv2.GaussianBlur(gray_norm, (5, 5), 0)

    # Area tengah 70% untuk meminimalkan gangguan tembok/latar pinggir
    ch0, ch1 = int(nh * 0.15), int(nh * 0.85)
    cw0, cw1 = int(nw * 0.15), int(nw * 0.85)
    gray_ctr = gray_blur[ch0:ch1, cw0:cw1]
    if gray_ctr.size == 0:
        gray_ctr = gray_blur

    gray_160 = cv2.resize(gray_blur, (160, 160))

    features: dict[str, float] = {}
    features.update(extract_glcm_features(gray_160))

    # LBP tekstur mikro (seragam vs acak)
    lbp = local_binary_pattern(gray_160, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    features["lbp_entropy"] = float(-np.sum(lbp_hist * np.log2(lbp_hist + 1e-9)))
    features["lbp_uniform_max"] = float(np.max(lbp_hist))

    # Orientasi gradien Sobel pada ROI penuh & area tengah
    features.update(_extract_orientation_stats(gray_blur, "roi"))
    features.update(_extract_orientation_stats(gray_ctr, "ctr"))

    # Auto-Canny adaptif berbasis median intensitas
    med = float(np.median(gray_blur))
    edges_roi = cv2.Canny(
        gray_blur, int(max(10.0, 0.66 * med)), int(min(255.0, 1.33 * med))
    )
    edges_ctr = edges_roi[ch0:ch1, cw0:cw1]
    edge_density = float(np.mean(edges_roi > 0))
    ctr_edge_density = float(np.mean(edges_ctr > 0))
    features["edge_density"] = edge_density
    features["ctr_edge_density"] = ctr_edge_density
    features["edge_ctr_ratio"] = float(ctr_edge_density / (edge_density + 1e-6))

    # Keteraturan profil proyeksi tepi sepanjang sumbu baris & kolom
    row_proj = np.mean(edges_roi > 0, axis=1)
    col_proj = np.mean(edges_roi > 0, axis=0)
    features["row_proj_cv"] = float(np.std(row_proj) / (np.mean(row_proj) + 1e-6))
    features["col_proj_cv"] = float(np.std(col_proj) / (np.mean(col_proj) + 1e-6))

    # Garis HoughLinesP & variansi sirkular sudut (periodik 180°)
    lines = cv2.HoughLinesP(
        edges_roi, 1, np.pi / 180, threshold=35, minLineLength=25, maxLineGap=10
    )
    line_angles: list[float] = []
    if lines is not None:
        for entry in lines:
            coords = entry.flatten()
            if len(coords) == 4:
                x1, y1, x2, y2 = coords
                rad = np.arctan2(float(y2 - y1), float(x2 - x1))
                line_angles.append(float(np.rad2deg(rad) % 180))

    if len(line_angles) > 2:
        rad2 = np.deg2rad(np.array(line_angles) * 2.0)
        r_len = float(np.hypot(np.mean(np.cos(rad2)), np.mean(np.sin(rad2))))
        features["line_circ_var"] = float(1.0 - r_len)
        features["line_angle_std"] = float(np.std(line_angles))
        features["line_count"] = float(len(line_angles))
    else:
        features["line_circ_var"] = 1.0
        features["line_angle_std"] = 90.0
        features["line_count"] = 0.0

    # HOG (keteraturan struktur spasial)
    hog_feats = hog(
        gray_160,
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
        visualize=False,
        feature_vector=True,
    )
    features["hog_entropy"] = float(
        -np.sum(np.maximum(hog_feats, 1e-9) * np.log2(np.maximum(hog_feats, 1e-9)))
    )
    features["hog_std"] = float(np.std(hog_feats))
    features["hog_p90"] = float(np.percentile(hog_feats, 90))

    # Kerapatan grid spasial 4x4
    grid_h, grid_w = max(1, edges_roi.shape[0] // 4), max(1, edges_roi.shape[1] // 4)
    grid_densities = [
        float(
            np.mean(
                edges_roi[
                    r_idx * grid_h : (r_idx + 1) * grid_h,
                    c_idx * grid_w : (c_idx + 1) * grid_w,
                ]
                > 0
            )
        )
        for r_idx in range(4)
        for c_idx in range(4)
    ]
    grid_std = float(np.std(grid_densities))
    features["grid_density_std"] = grid_std
    features["grid_density_cv"] = float(grid_std / (np.mean(grid_densities) + 1e-6))

    # Segmentasi kontur objek pada citra ternormalisasi
    thresh = cv2.adaptiveThreshold(
        gray_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        6,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    min_rects: list[Any] = []
    centroids: list[tuple[float, float]] = []
    box_angles: list[float] = []
    y_baselines: list[float] = []
    aspect_ratios: list[float] = []
    area_roi = max(1, nw * nh)

    for contour in cnts:
        area = cv2.contourArea(contour)
        if (0.005 * area_roi) < area < (0.35 * area_roi):
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((x, y, w, h))
            centroids.append((x + w / 2.0, y + h / 2.0))
            y_baselines.append(float(y + h))
            aspect_ratios.append(max(w, h) / (min(w, h) + 1e-5))
            rect = cv2.minAreaRect(contour)
            min_rects.append(rect)
            w_r, h_r = rect[1]
            ang_r = rect[2] + (90 if w_r < h_r else 0)
            box_angles.append(float(ang_r % 180))

    features["num_objects"] = float(len(boxes))
    features["obj_angle_std"] = (
        float(np.std(box_angles)) if len(box_angles) > 1 else 90.0
    )
    features["baseline_std"] = (
        float(np.std(y_baselines)) if len(y_baselines) > 1 else 100.0
    )
    features["aspect_ratio_std"] = (
        float(np.std(aspect_ratios)) if len(aspect_ratios) > 1 else 0.0
    )

    overlap_count = 0
    total_pairs = 0
    inter_distances: list[float] = []
    if len(boxes) > 1:
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                total_pairs += 1
                b1, b2 = boxes[i], boxes[j]
                if min(b1[0] + b1[2], b2[0] + b2[2]) > max(b1[0], b2[0]) and min(
                    b1[1] + b1[3], b2[1] + b2[3]
                ) > max(b1[1], b2[1]):
                    overlap_count += 1
                c1, c2 = centroids[i], centroids[j]
                inter_distances.append(float(np.hypot(c1[0] - c2[0], c1[1] - c2[1])))

        features["overlap_ratio"] = float(overlap_count / total_pairs)
        min_dists = [
            min(
                float(
                    np.hypot(
                        centroids[i][0] - centroids[j][0],
                        centroids[i][1] - centroids[j][1],
                    )
                )
                for j in range(len(centroids))
                if i != j
            )
            for i in range(len(centroids))
        ]
        features["nearest_dist_mean"] = float(np.mean(min_dists))
        features["nearest_dist_std"] = float(np.std(min_dists))
        features["dist_all_std"] = float(np.std(inter_distances))
    else:
        features["overlap_ratio"] = 0.0
        features["nearest_dist_mean"] = 100.0
        features["nearest_dist_std"] = 50.0
        features["dist_all_std"] = 50.0

    features.update(_compute_pair_features(boxes, centroids, box_angles))

    visuals: dict[str, str] = {}
    if include_visuals:
        visuals["original"] = encode_jpeg_data_url(img_rgb, quality=88)
        visuals["edges"] = _build_edges_visual(
            img_rgb, dx, dy, nw, nh, edges_roi, lines
        )
        visuals["contours"] = _build_contours_visual(
            img_rgb, dx, dy, boxes, min_rects, y_baselines
        )

    return features, visuals
