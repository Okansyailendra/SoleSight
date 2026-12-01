"""Ekstraksi 35 fitur citra PSD dan visualisasi preprocessing untuk SoleSight."""

from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, hog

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


def extract_color_features(
    img_rgb: np.ndarray, roi_mask: np.ndarray | None = None
) -> dict[str, float]:
    """Mengekstrak 13 momen warna statistik dari kanal RGB dan HSV."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    if roi_mask is None:
        roi_mask = np.ones((img_rgb.shape[0], img_rgb.shape[1]), dtype=bool)

    r_vals = img_rgb[:, :, 0][roi_mask].flatten()
    g_vals = img_rgb[:, :, 1][roi_mask].flatten()
    b_vals = img_rgb[:, :, 2][roi_mask].flatten()
    h_vals = hsv[:, :, 0][roi_mask].flatten()
    s_vals = hsv[:, :, 1][roi_mask].flatten()

    return {
        "mean_R": float(np.mean(r_vals)),
        "mean_G": float(np.mean(g_vals)),
        "mean_B": float(np.mean(b_vals)),
        "std_R": float(np.std(r_vals)),
        "std_G": float(np.std(g_vals)),
        "std_B": float(np.std(b_vals)),
        "skew_R": float(skew(r_vals)),
        "skew_G": float(skew(g_vals)),
        "skew_B": float(skew(b_vals)),
        "mean_H": float(np.mean(h_vals)),
        "std_H": float(np.std(h_vals)),
        "mean_S": float(np.mean(s_vals)),
        "std_S": float(np.std(s_vals)),
    }


def extract_glcm_features(img_gray: np.ndarray) -> dict[str, float]:
    """Mengekstrak 5 fitur tekstur Haralick dari matriks GLCM aras keabuan."""
    gray_small = cv2.resize(img_gray, (160, 160))
    glcm = graycomatrix(
        gray_small,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )

    energy = float(np.mean(graycoprops(glcm, "energy")))
    glcm_norm = glcm / (np.sum(glcm) + 1e-12)
    entropy_val = float(-np.sum(glcm_norm * np.log2(glcm_norm + 1e-12)))
    contrast = float(np.mean(graycoprops(glcm, "contrast")))
    correlation = float(np.mean(graycoprops(glcm, "correlation")))
    homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))

    return {
        "energy": energy,
        "entropy": entropy_val,
        "contrast": contrast,
        "correlation": correlation,
        "homogeneity": homogeneity,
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
    # Tampilkan tepi Canny dalam warna cyan-biru terang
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
    vis = img_rgb.copy()
    # Gelapkan sedikit agar garis kontur menonjol
    vis = (vis.astype(np.float32) * 0.65).astype(np.uint8)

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


def extract_comprehensive_features(
    img_pil: Image.Image, include_visuals: bool = False
) -> tuple[dict[str, float], dict[str, str]]:
    """Mengekstrak 35 fitur PSD dari objek PIL RGB dan opsional menghasilkan overlay visual."""
    img_raw = np.array(img_pil.convert("RGB"))
    img_rgb, (dx, dy, nw, nh) = letterbox_resize(img_raw, target_size=(448, 448))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    roi_mask = np.zeros((448, 448), dtype=bool)
    roi_mask[dy : dy + nh, dx : dx + nw] = True
    gray_roi = gray[dy : dy + nh, dx : dx + nw]
    gray_small = cv2.resize(gray_roi, (160, 160))

    color_feats = extract_color_features(img_rgb, roi_mask=roi_mask)
    glcm_feats = extract_glcm_features(gray_roi)

    # Aturan 3: Orientasi Gradien Sobel & Garis Hough
    gx = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180
    strong_mask = mag > np.percentile(mag, 80)
    strong_angles = ang[strong_mask]
    hist_ang, _ = np.histogram(strong_angles, bins=18, range=(0, 180))
    hist_norm = hist_ang / (hist_ang.sum() + 1e-9)
    ori_entropy = float(-np.sum(hist_norm * np.log2(hist_norm + 1e-9)))
    dom_angle_ratio = float(np.max(hist_norm))

    edges_roi = cv2.Canny(gray_roi, 50, 150)
    edge_density = float(np.mean(edges_roi > 0))
    lines = cv2.HoughLinesP(
        edges_roi, 1, np.pi / 180, threshold=40, minLineLength=30, maxLineGap=10
    )
    if lines is not None and len(lines) > 2:
        line_angles = []
        for entry in lines:
            line = entry.flatten()
            if len(line) == 4:
                x1, y1, x2, y2 = line
                rad = np.arctan2(float(y2 - y1), float(x2 - x1))
                line_angles.append(np.rad2deg(rad) % 180)
        line_angle_std = float(np.std(line_angles)) if line_angles else 90.0
        line_count = len(line_angles)
    else:
        line_angle_std = 90.0
        line_count = 0

    # Aturan 4: Persilangan Kontur Harris
    corners = cv2.cornerHarris(gray_small, 2, 3, 0.04)
    corner_count = float(np.sum(corners > 0.01 * corners.max()))
    corner_density = float(corner_count / (160 * 160))

    # HOG (Keteraturan Struktur Spasial)
    hog_feats = hog(
        gray_small,
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
        visualize=False,
        feature_vector=True,
    )
    hog_entropy = float(
        -np.sum(np.maximum(hog_feats, 1e-9) * np.log2(np.maximum(hog_feats, 1e-9)))
    )
    hog_std = float(np.std(hog_feats))

    # Segmentasi Kontur dan Aturan Objek
    thresh = cv2.adaptiveThreshold(
        gray_roi,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        7,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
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
            ang_r = rect[2]
            if w_r < h_r:
                ang_r += 90
            box_angles.append(float(ang_r % 180))

    num_objects = len(boxes)
    obj_angle_std = float(np.std(box_angles)) if len(box_angles) > 1 else 90.0
    baseline_std = float(np.std(y_baselines)) if len(y_baselines) > 1 else 100.0
    aspect_ratio_std = float(np.std(aspect_ratios)) if len(aspect_ratios) > 1 else 0.0

    overlap_count = 0
    total_pairs = 0
    inter_distances: list[float] = []
    if len(boxes) > 1:
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                total_pairs += 1
                b1, b2 = boxes[i], boxes[j]
                x_l = max(b1[0], b2[0])
                y_t = max(b1[1], b2[1])
                x_r = min(b1[0] + b1[2], b2[0] + b2[2])
                y_b = min(b1[1] + b1[3], b2[1] + b2[3])
                if x_r > x_l and y_b > y_t:
                    overlap_count += 1
                c1, c2 = centroids[i], centroids[j]
                inter_distances.append(float(np.hypot(c1[0] - c2[0], c1[1] - c2[1])))

        overlap_ratio = float(overlap_count / total_pairs) if total_pairs > 0 else 0.0
        min_dists = []
        for i in range(len(centroids)):
            dists_i = [
                float(np.hypot(centroids[i][0] - centroids[j][0], centroids[i][1] - centroids[j][1]))
                for j in range(len(centroids))
                if i != j
            ]
            if dists_i:
                min_dists.append(min(dists_i))
        nearest_dist_mean = float(np.mean(min_dists)) if min_dists else 100.0
        nearest_dist_std = float(np.std(min_dists)) if min_dists else 50.0
        dist_all_std = float(np.std(inter_distances)) if inter_distances else 50.0
    else:
        overlap_ratio = 0.0
        nearest_dist_mean = 100.0
        nearest_dist_std = 50.0
        dist_all_std = 50.0

    # Aturan 6: Kerapatan Grid Spasial 4x4
    grid_h, grid_w = max(1, gray_roi.shape[0] // 4), max(1, gray_roi.shape[1] // 4)
    grid_densities = []
    for r_idx in range(4):
        for c_idx in range(4):
            cell = edges_roi[
                r_idx * grid_h : (r_idx + 1) * grid_h,
                c_idx * grid_w : (c_idx + 1) * grid_w,
            ]
            grid_densities.append(np.mean(cell > 0) if cell.size > 0 else 0.0)
    grid_density_std = float(np.std(grid_densities))

    features: dict[str, float] = {}
    features.update(color_feats)
    features.update(glcm_feats)
    features.update(
        {
            "ori_entropy": ori_entropy,
            "dom_angle_ratio": dom_angle_ratio,
            "line_angle_std": line_angle_std,
            "line_count": float(line_count),
            "edge_density": edge_density,
            "corner_density": corner_density,
            "hog_entropy": hog_entropy,
            "hog_std": hog_std,
            "num_objects": float(num_objects),
            "obj_angle_std": obj_angle_std,
            "baseline_std": baseline_std,
            "aspect_ratio_std": aspect_ratio_std,
            "overlap_ratio": overlap_ratio,
            "nearest_dist_mean": nearest_dist_mean,
            "nearest_dist_std": nearest_dist_std,
            "dist_all_std": dist_all_std,
            "grid_density_std": grid_density_std,
        }
    )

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
