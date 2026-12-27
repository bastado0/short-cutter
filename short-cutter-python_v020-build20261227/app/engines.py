"""Подключение движков Whisper, установленных в data/engines/<engine> (portable/exe-режим).

В собранном exe фундамент (FastAPI, pywebview, OpenCV, sklearn и т.д.) лежит внутри бандла,
а тяжёлые движки (faster-whisper + CUDA-библиотеки, onnxruntime-directml, onnxruntime) ставятся
встроенным pip в data/engines/<engine>. Перед импортом движка его каталог добавляется в sys.path,
а все найденные там DLL — в путь загрузки Windows.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from . import config

_HANDLES: list[Any] = []
_ACTIVATED: set[str] = set()


def engine_dir(engine: str) -> Path:
    base = Path(getattr(config, "ENGINES_DIR", Path(config.DATA_DIR) / "engines"))
    return base / engine


def marker(engine: str) -> Path:
    """Файл-метка успешной установки пакетов движка."""
    return engine_dir(engine) / ".installed"


def is_installed(engine: str) -> bool:
    return marker(engine).is_file()


def _register_dll_dirs(root: Path) -> None:
    if os.name != "nt" or not root.is_dir():
        return
    dirs: list[str] = []
    for dll in root.rglob("*.dll"):
        d = str(dll.parent)
        if d not in dirs:
            dirs.append(d)
    # Сначала более специфичные подпапки (nvidia/*/bin, onnxruntime/capi, av.libs, ctranslate2)
    dirs.sort(key=lambda s: -len(s))
    for d in dirs:
        try:
            _HANDLES.append(os.add_dll_directory(d))
        except (OSError, AttributeError):
            pass
    if dirs:
        current = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(dirs + [current])


def activate(engine: str) -> Path:
    """Добавляет каталог движка в sys.path (и DLL в путь загрузки). Возвращает путь каталога."""
    name = (engine or "").strip().lower()
    target = engine_dir(name)
    if not target.is_dir():
        return target
    s = str(target)
    if s not in sys.path:
        sys.path.insert(0, s)
    if config.is_frozen() and name not in _ACTIVATED:
        _register_dll_dirs(target)
        _ACTIVATED.add(name)
    return target


def reset_cache() -> None:
    """Сбросить кеш активации (для тестов)."""
    _ACTIVATED.clear()
