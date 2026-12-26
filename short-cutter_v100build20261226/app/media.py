"""Обёртки над ffmpeg/ffprobe и мелкие утилиты для медиа."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from . import config

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run(cmd: list[str], cwd: str | Path | None = None, timeout: float | None = None,
        check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=config.process_creationflags(),
    )
    if check and proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise RuntimeError(f"Команда завершилась с кодом {proc.returncode}: {' '.join(map(str, cmd[:6]))}…\n{tail}")
    return proc


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path: str | Path) -> dict[str, Any]:
    proc = run([
        config.ffprobe_path(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ])
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise RuntimeError("В файле нет видеодорожки.")
    duration = 0.0
    for candidate in (info.get("format", {}).get("duration"), video.get("duration")):
        try:
            duration = float(candidate)
            if duration > 0:
                break
        except (TypeError, ValueError):
            continue
    fps = _parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate") or "30/1")
    return {
        "duration": duration,
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": fps or float(config.FPS),
        "has_audio": audio is not None,
        "audio_channels": int(audio.get("channels") or 0) if audio else 0,
        "video_codec": video.get("codec_name"),
    }


def _parse_fps(raw: str) -> float:
    try:
        if "/" in raw:
            num, den = raw.split("/", 1)
            return float(num) / float(den) if float(den) else 0.0
        return float(raw)
    except (ValueError, ZeroDivisionError):
        return 0.0


def extract_audio(src: str | Path, dst: str | Path) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run([
        config.ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst),
    ])
    if not dst.exists() or dst.stat().st_size < 2000:
        raise RuntimeError("Не удалось извлечь аудио (дорожка пустая или отсутствует).")
    return dst


def read_wav_16k(path: str | Path) -> tuple[list[float], int]:
    """Читает 16 кГц mono PCM16 WAV через ffmpeg (устойчиво к форматам) в numpy-массив."""
    import numpy as np

    proc = subprocess.run(
        [config.ffmpeg_path(), "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, creationflags=config.process_creationflags(),
    )
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg не смог прочитать WAV: " + proc.stderr.decode("utf-8", "replace")[-500:])
    samples = np.frombuffer(proc.stdout, dtype="<i2").astype("float32") / 32768.0
    return samples, 16000


_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def safe_slug(text: str, max_len: int = 36) -> str:
    text = (text or "").lower()
    out = "".join(_TRANSLIT.get(ch, ch) for ch in text)
    out = re.sub(r"[^a-z0-9]+", "-", out).strip("-")
    return (out or "clip")[:max_len].strip("-") or "clip"


def safe_filename(name: str) -> str:
    name = os.path.basename(name.replace("\\", "/"))
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return name or "video.mp4"
