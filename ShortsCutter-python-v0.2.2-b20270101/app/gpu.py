"""Определение видеокарты и рекомендуемого движка Whisper.

NVIDIA → CUDA (faster-whisper/CTranslate2), AMD → DirectML (ONNX Runtime), иначе CPU.
Результат кешируется на время работы процесса; для тестов есть detect(refresh=True).
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
from typing import Any

_LOCK = threading.Lock()
_CACHE: dict[str, Any] | None = None

_NO_WINDOW = int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0

# Порядок предпочтения дискретных карт (iGPU Intel не должен перебивать дискретную AMD/NVIDIA).
_VENDOR_PRIORITY = ("nvidia", "amd", "intel")


def _run(cmd: list[str], timeout: float = 8.0) -> str:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            creationflags=_NO_WINDOW, encoding="utf-8", errors="replace",
        )
    except Exception:  # noqa: BLE001
        return ""
    return (proc.stdout or "").strip()


def vendor_of(name: str) -> str:
    """Вендор по имени адаптера из WMI/DirectX."""
    n = (name or "").lower()
    if any(k in n for k in ("nvidia", "geforce", "quadro", "tesla", "rtx", "gtx", "titan")):
        return "nvidia"
    if any(k in n for k in ("amd", "radeon", "firepro", "instinct", " ati ", "ati radeon")):
        return "amd"
    if any(k in n for k in ("intel", "iris", "uhd graphics", "hd graphics")):
        return "intel"
    return "none"


def _windows_gpu_names() -> list[str]:
    ps = [
        "powershell", "-NoProfile", "-NonInteractive", "-Command",
        "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name | ConvertTo-Json -Compress",
    ]
    out = _run(ps)
    names: list[str] = []
    if out:
        try:
            data = json.loads(out)
            if isinstance(data, str):
                data = [data]
            names = [str(x).strip() for x in data if str(x).strip()]
        except Exception:  # noqa: BLE001
            names = [line.strip() for line in out.splitlines() if line.strip()]
    if not names:
        out = _run(["wmic", "path", "win32_VideoController", "get", "name"])
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        names = lines[1:] if len(lines) > 1 else lines
    return names


def _posix_gpu_names() -> list[str]:
    out = _run(["lspci"])
    names: list[str] = []
    for line in out.splitlines():
        low = line.lower()
        if any(k in low for k in ("vga compatible", "3d controller", "display controller")):
            names.append(line.split(":", 2)[-1].strip())
    return names


def _gpu_names() -> list[str]:
    if os.name == "nt":
        return _windows_gpu_names()
    return _posix_gpu_names()


def recommended_device(vendor: str) -> str:
    """Рекомендуемое устройство Whisper для вендора: cuda | directml | cpu."""
    if vendor == "nvidia":
        return "cuda"
    if vendor == "amd":
        return "directml"
    return "cpu"


def detect(refresh: bool = False) -> dict[str, Any]:
    """Возвращает сведения о GPU: vendor, name, gpus, recommended_device."""
    global _CACHE
    with _LOCK:
        if _CACHE is not None and not refresh:
            return dict(_CACHE)
        gpus: list[dict[str, str]] = []
        for raw in _gpu_names():
            vendor = vendor_of(raw)
            if vendor == "none":
                continue
            gpus.append({"name": raw, "vendor": vendor})
        vendors = {g["vendor"] for g in gpus}
        primary = next((v for v in _VENDOR_PRIORITY if v in vendors), "none")
        primary_name = next((g["name"] for g in gpus if g["vendor"] == primary), "")
        info: dict[str, Any] = {
            "vendor": primary,
            "name": primary_name,
            "gpus": gpus,
            "has_nvidia": "nvidia" in vendors,
            "has_amd": "amd" in vendors,
            "recommended_device": recommended_device(primary),
        }
        _CACHE = info
        return dict(info)


def label(info: dict[str, Any] | None = None) -> str:
    """Человекочитаемое описание для UI/логов."""
    info = info or detect()
    if info.get("vendor") == "none":
        return "видеокарта не найдена"
    return f"{info.get('name') or info.get('vendor')} ({info.get('vendor')})"
