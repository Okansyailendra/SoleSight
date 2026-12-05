"""Helper komunikasi HTTP dan UDP discovery untuk perangkat ESP32-CAM (ShoeSense-CAM)."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Literal

DEFAULT_ESP32_URL = "http://192.168.4.1"
DEFAULT_CANDIDATE_URLS = (
    "http://192.168.4.1",
    "http://shoesense-cam.local",
)
UDP_DISCOVER_PORT = 4210
UDP_DISCOVER_MESSAGE = b"SHOESENSE_DISCOVER"


def normalize_esp32_url(raw_url: str) -> str:
    """Validasi dan normalisasi alamat base URL ESP32-CAM."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        cleaned = DEFAULT_ESP32_URL
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"

    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL ESP32 tidak valid. Gunakan format seperti http://192.168.4.1")

    return f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"


def _http_get(url: str, timeout: float) -> tuple[bytes, str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SoleSight-Backend/1.0", "Connection": "close"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = resp.headers.get("Content-Type", "")
        return resp.read(), content_type


def fetch_esp32_capture(base_url: str, timeout: float = 6.0) -> bytes:
    """Ambil satu frame JPEG dari endpoint /capture ESP32-CAM."""
    normalized = normalize_esp32_url(base_url)
    data, _ = _http_get(f"{normalized}/capture", timeout=timeout)
    if not data:
        raise ValueError("ESP32 mengembalikan gambar kosong.")
    return data


def fetch_esp32_status(base_url: str, timeout: float = 3.0) -> dict[str, Any]:
    """Ambil JSON status perangkat dari endpoint /status ESP32-CAM."""
    normalized = normalize_esp32_url(base_url)
    raw, _ = _http_get(f"{normalized}/status", timeout=timeout)
    try:
        payload = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise ValueError("Respon /status ESP32 bukan JSON yang valid.") from exc

    if isinstance(payload, dict):
        payload.setdefault("url", normalized)
        return payload
    return {"url": normalized, "raw": payload}


def set_esp32_led(
    base_url: str,
    state: Literal["on", "off"],
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Nyalakan atau matikan LED indikator pada ESP32-CAM."""
    normalized = normalize_esp32_url(base_url)
    raw, _ = _http_get(f"{normalized}/led?state={state}", timeout=timeout)
    return {
        "ok": True,
        "state": state,
        "url": normalized,
        "response": raw.decode("utf-8", errors="replace").strip(),
    }


def _udp_discover(timeout: float = 1.2) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.35)
        sock.sendto(UDP_DISCOVER_MESSAGE, ("255.255.255.255", UDP_DISCOVER_PORT))

        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(2048)
            except TimeoutError:
                continue
            except OSError:
                break

            text = data.decode("utf-8", errors="replace").strip()
            info: dict[str, Any]
            try:
                parsed = json.loads(text)
                info = parsed if isinstance(parsed, dict) else {"raw": parsed}
            except json.JSONDecodeError:
                info = {"raw": text}

            ip = str(info.get("ip") or addr[0])
            url = f"http://{ip}"
            if url not in seen_urls:
                seen_urls.add(url)
                info["ip"] = ip
                info["url"] = url
                info["source"] = "udp"
                devices.append(info)
    except OSError:
        pass
    finally:
        sock.close()

    return devices


def discover_esp32() -> dict[str, Any]:
    """Cari perangkat ESP32-CAM via UDP port 4210 serta cek host standar."""
    devices = _udp_discover()
    seen_urls = {d["url"] for d in devices if "url" in d}

    for candidate in DEFAULT_CANDIDATE_URLS:
        if candidate in seen_urls:
            continue
        try:
            status = fetch_esp32_status(candidate, timeout=1.5)
            status["url"] = candidate
            status["source"] = "probe"
            devices.append(status)
            seen_urls.add(candidate)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            continue

    return {
        "found": len(devices) > 0,
        "devices": devices,
        "recommended_url": devices[0]["url"] if devices else DEFAULT_ESP32_URL,
    }
