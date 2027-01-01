"""Пользовательские настройки: хранятся в таблице settings и применяются к config.

Настраивается:
- модель Whisper (tiny/base/small/medium/large-v3 и др. из deps.WHISPER_MODEL_SIZES);
- устройство обработки (auto/cuda/directml/cpu);
- папка экспорта готовых клипов (может быть вне data/);
- режим производительности (background — бережёт ПК, maximum — все ядра).
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from . import config, db

log = logging.getLogger("shorts.settings")

KEY_MODEL = "whisper_model"
KEY_DEVICE = "whisper_device"
KEY_EXPORT_DIR = "export_dir"
KEY_PERFORMANCE = "performance_mode"
SETTING_KEYS = (KEY_MODEL, KEY_DEVICE, KEY_EXPORT_DIR, KEY_PERFORMANCE)

WHISPER_DEVICES = ("auto", "cuda", "directml", "cpu")
PERFORMANCE_MODES = ("background", "maximum")

# Стандартные варианты для выпадающего списка (API принимает и остальные имена из deps).
WHISPER_MODEL_OPTIONS = (
    {"value": "tiny", "label": "tiny — самая быстрая", "size": "≈75 МБ"},
    {"value": "base", "label": "base — быстрая", "size": "≈145 МБ"},
    {"value": "small", "label": "small — компромисс", "size": "≈460 МБ"},
    {"value": "medium", "label": "medium — баланс качества", "size": "≈1.5 ГБ"},
    {"value": "large-v3", "label": "large-v3 — лучшее качество", "size": "≈3 ГБ"},
)

WHISPER_DEVICE_OPTIONS = (
    {"value": "auto", "label": "Авто — CUDA для NVIDIA, DirectML для AMD, иначе CPU"},
    {"value": "cuda", "label": "CUDA / NVIDIA GPU (с откатом на CPU)"},
    {"value": "directml", "label": "DirectML / AMD GPU (с откатом на CPU)"},
    {"value": "cpu", "label": "Только CPU"},
)

PERFORMANCE_OPTIONS = (
    {"value": "background", "label": "Фоновый — бережно к ресурсам ПК",
     "detail": "Пониженный приоритет ffmpeg и половина ядер CPU для Whisper и рендера."},
    {"value": "maximum", "label": "Максимальный — быстрее всего",
     "detail": "Обычный приоритет процессов и все ядра CPU: ПК может подтормаживать во время обработки."},
)

_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Значения по умолчанию и валидация
# ---------------------------------------------------------------------------
def _defaults() -> dict[str, str]:
    default_model = str(getattr(config, "DEFAULT_WHISPER_MODEL", None) or config.WHISPER_MODEL or "medium").strip()
    default_device = str(getattr(config, "DEFAULT_WHISPER_DEVICE", None) or config.WHISPER_DEVICE or "auto").strip().lower()
    if default_device not in WHISPER_DEVICES:
        default_device = "auto"
    default_export = getattr(config, "DEFAULT_EXPORT_DIR", None) or (config.DATA_DIR / "exports")
    default_perf = str(getattr(config, "DEFAULT_PERFORMANCE_MODE", None) or "background").strip().lower()
    if default_perf not in PERFORMANCE_MODES:
        default_perf = "background"
    return {
        KEY_MODEL: default_model,
        KEY_DEVICE: default_device,
        KEY_EXPORT_DIR: str(Path(default_export).resolve()),
        KEY_PERFORMANCE: default_perf,
    }


def _allowed_models() -> tuple[str, ...]:
    from . import deps  # локальный импорт, чтобы не плодить циклы при старте

    return tuple(deps.WHISPER_MODEL_SIZES.keys())


def _validate_model(raw: Any) -> str:
    value = str(raw or "").strip()
    if not value:
        raise ValueError("Не указана модель Whisper.")
    if value in _allowed_models():
        return value
    # Разрешаем путь к локальной папке модели (например, из WHISPER_MODEL).
    if "/" in value or "\\" in value or Path(value).drive:
        path = Path(os.path.expandvars(value)).expanduser()
        if path.is_dir():
            return str(path.resolve())
    raise ValueError(
        "Неизвестная модель Whisper. Доступно: " + ", ".join(_allowed_models()) + "."
    )


def _validate_device(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    if value not in WHISPER_DEVICES:
        raise ValueError("Неизвестное устройство обработки. Доступно: auto, cuda, directml, cpu.")
    return value


def _validate_performance(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    if value not in PERFORMANCE_MODES:
        raise ValueError("Неизвестный режим производительности. Доступно: background, maximum.")
    return value


def _validate_export_dir(raw: Any) -> str:
    value = str(raw or "").strip()
    defaults = _defaults()
    if not value:
        value = defaults[KEY_EXPORT_DIR]
    if "\x00" in value:
        raise ValueError("Некорректный путь папки экспорта.")
    path = Path(os.path.expandvars(value)).expanduser()
    try:
        path = path.resolve()
    except OSError as exc:
        raise ValueError(f"Некорректный путь папки экспорта: {exc}") from exc
    if path == Path(path.anchor) or path.parent == path:
        raise ValueError("Нельзя выбрать корень диска как папку экспорта.")
    if path == config.DATA_DIR.resolve():
        raise ValueError("Выберите отдельную папку для экспорта, а не корень папки данных.")
    if path.exists() and not path.is_dir():
        raise ValueError(f"Путь папки экспорта указывает на файл: {path}")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"Не удалось создать папку экспорта «{path}»: {exc}")
    return str(path)


def _validate_all(raw: dict[str, Any]) -> dict[str, str]:
    defaults = _defaults()
    values = {
        KEY_MODEL: raw.get(KEY_MODEL, defaults[KEY_MODEL]),
        KEY_DEVICE: raw.get(KEY_DEVICE, defaults[KEY_DEVICE]),
        KEY_EXPORT_DIR: raw.get(KEY_EXPORT_DIR, defaults[KEY_EXPORT_DIR]),
        KEY_PERFORMANCE: raw.get(KEY_PERFORMANCE, defaults[KEY_PERFORMANCE]),
    }
    return {
        KEY_MODEL: _validate_model(values[KEY_MODEL]),
        KEY_DEVICE: _validate_device(values[KEY_DEVICE]),
        KEY_EXPORT_DIR: _validate_export_dir(values[KEY_EXPORT_DIR]),
        KEY_PERFORMANCE: _validate_performance(values[KEY_PERFORMANCE]),
    }


# ---------------------------------------------------------------------------
# Применение к config
# ---------------------------------------------------------------------------
def _apply(values: dict[str, str]) -> None:
    config.WHISPER_MODEL = values[KEY_MODEL]
    config.WHISPER_DEVICE = values[KEY_DEVICE]
    config.EXPORT_DIR = Path(values[KEY_EXPORT_DIR])
    config.PERFORMANCE_MODE = values[KEY_PERFORMANCE]


def _clear_model_cache() -> None:
    try:
        from . import transcribe

        transcribe.clear_model_cache()
    except Exception:  # noqa: BLE001
        pass


def load_settings() -> dict[str, str]:
    """Читает сохранённые настройки из БД и применяет их к config (вызывается при старте)."""
    defaults = _defaults()
    stored: dict[str, str] = {}
    try:
        with db.db() as conn:
            rows = conn.execute(
                "SELECT key, value FROM settings WHERE key IN (?,?,?,?)", SETTING_KEYS
            ).fetchall()
        raw = {r["key"]: r["value"] for r in rows}
    except Exception as exc:  # noqa: BLE001
        log.warning("Не удалось прочитать настройки из БД: %s", exc)
        raw = {}
    for key in SETTING_KEYS:
        candidate = raw.get(key, defaults[key])
        try:
            if key == KEY_MODEL:
                stored[key] = _validate_model(candidate)
            elif key == KEY_DEVICE:
                stored[key] = _validate_device(candidate)
            elif key == KEY_EXPORT_DIR:
                stored[key] = _validate_export_dir(candidate)
            else:
                stored[key] = _validate_performance(candidate)
        except ValueError as exc:
            log.warning("Настройка %s=%r проигнорирована: %s", key, candidate, exc)
            stored[key] = defaults[key]
    with _LOCK:
        _apply(stored)
        _clear_model_cache()
    return stored


def current_values() -> dict[str, str]:
    return {
        KEY_MODEL: config.WHISPER_MODEL,
        KEY_DEVICE: config.WHISPER_DEVICE,
        KEY_EXPORT_DIR: str(Path(config.EXPORT_DIR).resolve()),
        KEY_PERFORMANCE: config.PERFORMANCE_MODE,
    }


# ---------------------------------------------------------------------------
# Публичный API (для сервера и тестов)
# ---------------------------------------------------------------------------
def _model_options(current: str, default: str) -> list[dict[str, str]]:
    from . import deps

    options: list[dict[str, str]] = [dict(item) for item in WHISPER_MODEL_OPTIONS]
    known = {item["value"] for item in options}
    extra = [current, default]
    if current in deps.WHISPER_MODEL_SIZES and current not in known:
        extra.append(current)
    seen: set[str] = set()
    for value in extra:
        if not value or value in known or value in seen:
            continue
        seen.add(value)
        size = deps.WHISPER_MODEL_SIZES.get(value, "")
        options.append({"value": value, "label": value, "size": size})
    return options


def serialize_settings() -> dict[str, Any]:
    values = current_values()
    defaults = _defaults()
    from . import deps, gpu

    model_status = deps.whisper_model_status(values[KEY_MODEL])
    return {
        **values,
        "values": values,
        "defaults": defaults,
        "gpu": gpu.detect(),
        "options": {
            "whisper_models": _model_options(values[KEY_MODEL], defaults[KEY_MODEL]),
            "whisper_devices": [dict(x) for x in WHISPER_DEVICE_OPTIONS],
            "performance_modes": [dict(x) for x in PERFORMANCE_OPTIONS],
        },
        "model_status": model_status,
        "cpu_count": config.cpu_count(),
        "threads_background": config.performance_threads("background"),
        "threads_maximum": config.performance_threads("maximum"),
    }


def update_settings(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Проверяет, сохраняет в БД и применяет переданные поля (остальные не меняются)."""
    body = dict(payload or {})
    with _LOCK:
        values = current_values()
        provided = {k: body[k] for k in SETTING_KEYS if k in body and body[k] is not None}
        # Сначала валидируем только изменённые поля (текущие значения уже валидны).
        for key, raw in provided.items():
            if key == KEY_MODEL:
                values[key] = _validate_model(raw)
            elif key == KEY_DEVICE:
                values[key] = _validate_device(raw)
            elif key == KEY_EXPORT_DIR:
                values[key] = _validate_export_dir(raw)
            elif key == KEY_PERFORMANCE:
                values[key] = _validate_performance(raw)
        with db.db() as conn:
            for key in SETTING_KEYS:
                conn.execute(
                    "INSERT INTO settings(key,value) VALUES(?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, values[key]),
                )
        _apply(values)
        _clear_model_cache()
    return serialize_settings()
