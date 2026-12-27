"""Настройки приложения. Всё можно переопределить переменными окружения."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .version import APP_BUILD, APP_NAME, APP_VERSION, version_string  # noqa: F401


def is_frozen() -> bool:
    """True, если код запущен из собранного PyInstaller exe."""
    return bool(getattr(sys, "frozen", False))


def _base_dir() -> Path:
    """Каталог ресурсов: в exe — распакованный бандл (_MEIPASS), иначе корень проекта."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", str(Path(sys.executable).resolve().parent))).resolve()
    return Path(__file__).resolve().parent.parent


ROOT = _base_dir()
# Портативный режим: в exe папка data лежит рядом с ShortsCutter.exe, а не внутри _internal.
EXE_DIR = Path(sys.executable).resolve().parent if is_frozen() else ROOT
DATA_DIR = Path(os.environ.get("SHORTS_DATA_DIR", EXE_DIR / "data")).resolve()
INBOX_DIR = DATA_DIR / "inbox"
WORK_DIR = DATA_DIR / "work"
PREVIEW_DIR = DATA_DIR / "previews"
RENDER_DIR = DATA_DIR / "renders"
DEFAULT_EXPORT_DIR = DATA_DIR / "exports"
EXPORT_DIR = DEFAULT_EXPORT_DIR  # может быть изменена в настройках (app/settings.py)
PROJECT_DIR = DATA_DIR / "projects"
MODEL_DIR = DATA_DIR / "models"
SYNTH_DIR = DATA_DIR / "synthetic"
TOOLS_DIR = DATA_DIR / "tools"
FFMPEG_INSTALL_DIR = TOOLS_DIR / "ffmpeg"  # сюда скачивается ffmpeg из диалога зависимостей
FFMPEG_DOWNLOAD_URL = os.environ.get(
    "FFMPEG_DOWNLOAD_URL", "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
)
STATIC_DIR = ROOT / "app" / "static"
DB_PATH = DATA_DIR / "shorts.db"

# --- Движки Whisper для portable/exe-сборки --------------------------------
ENGINES_DIR = DATA_DIR / "engines"  # сюда встроенный pip ставит движки: engines/cuda|directml|cpu

# --- Ограничения безопасности загрузок -------------------------------------
MAX_UPLOAD_BYTES = max(1, int(float(os.environ.get("MAX_UPLOAD_MB", "8192")) * 1024 * 1024))
MAX_DOWNLOAD_BYTES = max(1, int(float(os.environ.get("MAX_DOWNLOAD_MB", "4096")) * 1024 * 1024))

# --- Видео / рендер -------------------------------------------------------
TARGET_W = 1080
TARGET_H = 1920
PREVIEW_W = 540
PREVIEW_H = 960
FPS = 30
PREVIEW_TOP_N = int(os.environ.get("PREVIEW_TOP_N", "8"))
MAX_CANDIDATES = int(os.environ.get("MAX_CANDIDATES", "12"))
CLIP_LIMIT_MIN = 1
CLIP_LIMIT_MAX = max(CLIP_LIMIT_MIN, int(os.environ.get("CLIP_LIMIT_MAX", "100")))  # режим «заданное количество»

# --- Кандидаты ------------------------------------------------------------
CLIP_MIN = float(os.environ.get("CLIP_MIN", "15"))
CLIP_MAX = float(os.environ.get("CLIP_MAX", "58"))
CLIP_TARGET = float(os.environ.get("CLIP_TARGET", "32"))

# --- Whisper --------------------------------------------------------------
DEFAULT_WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "medium")
DEFAULT_WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")  # auto | cuda | directml | cpu
WHISPER_MODEL = DEFAULT_WHISPER_MODEL
WHISPER_DEVICE = DEFAULT_WHISPER_DEVICE
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "")  # пусто = авто
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "ru")  # "auto" для автоопределения

# --- Производительность ----------------------------------------------------
PERFORMANCE_MODES = ("background", "maximum")
DEFAULT_PERFORMANCE_MODE = os.environ.get("PERFORMANCE_MODE", "background").strip().lower()
if DEFAULT_PERFORMANCE_MODE not in PERFORMANCE_MODES:
    DEFAULT_PERFORMANCE_MODE = "background"
PERFORMANCE_MODE = DEFAULT_PERFORMANCE_MODE  # background | maximum (меняется в настройках)

# --- Ранкер ---------------------------------------------------------------
MIN_TRAIN_SAMPLES = int(os.environ.get("MIN_TRAIN_SAMPLES", "8"))
RANKER_BLEND = float(os.environ.get("RANKER_BLEND", "0.5"))  # вес ML-скора при активной модели

# --- LLM-скоринг (опционально; без ключа используется только эвристика) ----
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")


def ensure_dirs() -> None:
    for d in (DATA_DIR, INBOX_DIR, WORK_DIR, PREVIEW_DIR, RENDER_DIR, EXPORT_DIR, PROJECT_DIR,
              MODEL_DIR, ENGINES_DIR, SYNTH_DIR, TOOLS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Производительность: фоновый режим бережёт ПК, максимальный использует все ядра
# ---------------------------------------------------------------------------
_CREATE_NO_WINDOW = int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def cpu_count() -> int:
    try:
        return max(1, int(os.cpu_count() or 1))
    except Exception:  # noqa: BLE001
        return 1


def performance_threads(mode: str | None = None) -> int:
    """Число потоков CPU для обработки: в фоне — половина ядер, в максимуме — все."""
    total = cpu_count()
    current = (mode or PERFORMANCE_MODE or "background").strip().lower()
    if current == "maximum":
        return total
    return max(1, total // 2)


def performance_ffmpeg_threads(mode: str | None = None) -> int | None:
    """Лимит потоков для ffmpeg: None — не ограничивать (максимальный режим)."""
    current = (mode or PERFORMANCE_MODE or "background").strip().lower()
    if current == "maximum":
        return None
    return performance_threads("background")


def process_creationflags() -> int:
    """Флаги создания подпроцессов: без окна; в фоновом режиме — пониженный приоритет."""
    flags = _CREATE_NO_WINDOW
    if os.name == "nt" and (PERFORMANCE_MODE or "background").strip().lower() != "maximum":
        flags |= _BELOW_NORMAL_PRIORITY_CLASS
    return flags


# ---------------------------------------------------------------------------
# Пути экспорта: относительные храним относительно DATA_DIR, внешние — абсолютно
# ---------------------------------------------------------------------------
def resolve_stored_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else DATA_DIR / path


def store_path(path: str | Path) -> str:
    """Компактное представление пути для БД: относительно DATA_DIR, если он внутри."""
    resolved = Path(path).resolve()
    data_root = DATA_DIR.resolve()
    try:
        return resolved.relative_to(data_root).as_posix()
    except ValueError:
        return str(resolved)


def export_web_url(candidate_id: int, export_path: str | None) -> str | None:
    """URL готового short.mp4: /data/... для папок внутри DATA_DIR, иначе API-эндпоинт."""
    if not export_path:
        return None
    folder = resolve_stored_path(export_path).resolve()
    try:
        rel = folder.relative_to(DATA_DIR.resolve()).as_posix()
        return "/data/" + rel + "/short.mp4"
    except ValueError:
        return f"/api/candidates/{int(candidate_id)}/export"


def _candidates_for(name: str) -> list[Path]:
    exe = f"{name}.exe" if os.name == "nt" else name
    out: list[Path] = []
    env_val = os.environ.get(f"{name.upper()}_BIN")
    if env_val:
        out.append(Path(env_val))
    # скачанная через диалог зависимостей сборка в data/tools/ffmpeg имеет приоритет, затем комплектная tools/ffmpeg
    for tools in (FFMPEG_INSTALL_DIR, ROOT / "tools" / "ffmpeg"):
        if not tools.exists():
            continue
        direct = tools / exe
        if direct.exists():
            out.append(direct)
        out.extend(sorted(tools.rglob(exe)))
        bin_direct = tools / "bin" / exe
        if bin_direct.exists():
            out.append(bin_direct)
    which = shutil.which(name)
    if which:
        out.append(Path(which))
    # убираем дубли, сохраняя порядок приоритета
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in out:
        key = str(p).lower() if os.name == "nt" else str(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def ffmpeg_path() -> str:
    for p in _candidates_for("ffmpeg"):
        if p.exists():
            return str(p)
    raise RuntimeError(
        "ffmpeg не найден. Установите ffmpeg (winget install Gyan.FFmpeg) "
        "или положите сборку в tools/ffmpeg, либо задайте FFMPEG_BIN."
    )


def ffprobe_path() -> str:
    ff = Path(ffmpeg_path())
    probe = ff.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if probe.exists():
        return str(probe)
    for p in _candidates_for("ffprobe"):
        if p.exists():
            return str(p)
    raise RuntimeError("ffprobe не найден рядом с ffmpeg.")


def whisper_language() -> str | None:
    lang = (WHISPER_LANGUAGE or "").strip().lower()
    return None if lang in ("", "auto", "none") else lang
