"""Helper kamera USB/V4L2 lokal (termasuk Kinect Xbox 360) via OpenCV."""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

VIDEO4LINUX_DIR = Path("/sys/class/video4linux")
IDLE_TIMEOUT_SECONDS = 25.0


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _parse_video_index(name: str) -> int | None:
    match = re.fullmatch(r"video(\d+)", name)
    return int(match.group(1)) if match else None


def _detect_kinect(raw_name: str, uevent: str) -> bool:
    lowered_name = raw_name.lower()
    lowered_uevent = uevent.lower()
    return (
        "driver=kinect" in lowered_uevent
        or "45e/2ae" in lowered_uevent
        or "kinect" in lowered_name
        or "gspca" in lowered_name
    )


def list_local_cameras() -> list[dict[str, Any]]:
    """Daftar kamera V4L2 lokal tanpa membuka lock device yang sedang dipakai."""
    if not VIDEO4LINUX_DIR.exists():
        return []

    devices: list[dict[str, Any]] = []
    entries = sorted(
        VIDEO4LINUX_DIR.iterdir(),
        key=lambda p: (_parse_video_index(p.name) is None, _parse_video_index(p.name) or 0),
    )

    for entry in entries:
        idx = _parse_video_index(entry.name)
        if idx is None:
            continue

        # Skip node metadata UVC (umumnya index != 0 pada kamera modern).
        node_index = _read_text(entry / "index")
        if node_index and node_index != "0":
            continue

        raw_name = _read_text(entry / "name") or f"Video Device {idx}"
        # Bersihkan kutip berlebih seperti `'OBS` dari v4l2loopback.
        clean_name = raw_name.strip("'\" ")
        uevent = _read_text(entry / "device" / "uevent")
        is_kinect = _detect_kinect(clean_name, uevent)
        device_path = f"/dev/video{idx}"

        if is_kinect:
            label = f"Kinect Xbox 360 ({device_path})"
        else:
            label = f"{clean_name} ({device_path})"

        devices.append(
            {
                "index": idx,
                "device_path": device_path,
                "name": clean_name,
                "label": label,
                "is_kinect": is_kinect,
            }
        )

    devices.sort(key=lambda d: (not d["is_kinect"], d["index"]))
    return devices


class LocalCameraManager:
    """Mengelola satu sesi aktif OpenCV VideoCapture agar bebas konflik EBUSY."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._device_index: int | None = None
        self._latest_bgr: np.ndarray | None = None
        self._last_error: str | None = None
        self._last_access: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _open_capture(self, device_index: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(device_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Kamera /dev/video{device_index} tidak dapat dibuka. "
                "Pastikan kabel/adaptor terpasang dan tidak dipakai aplikasi lain."
            )
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self, device_index: int) -> None:
        """Buka kamera lokal dan mulai thread pembaca frame bila belum aktif."""
        with self._lock:
            self._last_access = time.monotonic()
            if (
                self._cap is not None
                and self._device_index == device_index
                and self._thread is not None
                and self._thread.is_alive()
            ):
                return

            self._stop_locked()
            cap = self._open_capture(device_index)

            first_frame: np.ndarray | None = None
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    first_frame = frame
                    break
                time.sleep(0.05)

            if first_frame is None:
                cap.release()
                raise RuntimeError(
                    f"Kamera /dev/video{device_index} terbuka, tetapi gagal membaca frame video."
                )

            with self._frame_lock:
                self._latest_bgr = first_frame
                self._last_error = None

            self._cap = cap
            self._device_index = device_index
            self._last_access = time.monotonic()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._reader_loop,
                name=f"local-camera-{device_index}",
                daemon=True,
            )
            self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            if time.monotonic() - self._last_access > IDLE_TIMEOUT_SECONDS:
                should_stop = False
                with self._lock:
                    if time.monotonic() - self._last_access > IDLE_TIMEOUT_SECONDS:
                        logger.info("Menutup kamera /dev/video%s karena idle.", self._device_index)
                        self._stop_locked(join_thread=False)
                        should_stop = True
                if should_stop:
                    break

            cap = self._cap
            if cap is None:
                break

            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                with self._frame_lock:
                    self._latest_bgr = frame
                    self._last_error = None
                time.sleep(0.015)
            else:
                with self._frame_lock:
                    self._last_error = "Gagal membaca frame dari kamera USB."
                time.sleep(0.08)

    def _stop_locked(self, join_thread: bool = True) -> None:
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if join_thread and thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._device_index = None
        with self._frame_lock:
            self._latest_bgr = None

    def stop(self) -> None:
        """Hentikan stream kamera aktif dan lepaskan device."""
        with self._lock:
            self._stop_locked()

    def touch(self) -> None:
        self._last_access = time.monotonic()

    def get_latest_bgr(self, device_index: int) -> np.ndarray:
        """Pastikan device aktif lalu kembalikan salinan frame BGR terbaru."""
        self.start(device_index)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self._frame_lock:
                if self._latest_bgr is not None:
                    self._last_access = time.monotonic()
                    return self._latest_bgr.copy()
                err = self._last_error
            if err:
                break
            time.sleep(0.03)
        raise RuntimeError(
            self._last_error or f"Frame dari /dev/video{device_index} belum tersedia."
        )

    def get_latest_jpeg(self, device_index: int, quality: int = 82) -> bytes:
        """Ambil frame terbaru dalam format JPEG."""
        frame = self.get_latest_bgr(device_index)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("Gagal mengonversi frame kamera menjadi JPEG.")
        return buf.tobytes()

    def get_latest_pil(self, device_index: int) -> Image.Image:
        """Ambil frame terbaru sebagai objek PIL Image RGB."""
        frame = self.get_latest_bgr(device_index)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def status(self) -> dict[str, Any]:
        return {
            "active": self._cap is not None and self._thread is not None and self._thread.is_alive(),
            "device_index": self._device_index,
            "error": self._last_error,
        }
