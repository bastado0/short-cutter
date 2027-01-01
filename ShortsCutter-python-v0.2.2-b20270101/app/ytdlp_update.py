"""Автономное обновление yt-dlp поверх встроенной версии.

Обновлённый пакет ставится в data/engines/ytdlp и подключается через собственный
MetaPathFinder, который перехватывает импорт `yt_dlp*` раньше FrozenImporter
(в exe) или обычного PathFinder. Если обновления нет/оно не удалось — работает
встроенная версия.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import json
import re
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import config, engines

ProgressCb = Callable[[str, float | None], None]

PYPI_JSON_URL = "https://pypi.org/pypi/yt-dlp/json"
ENGINE = "ytdlp"
_LOCK = threading.RLock()
_FINDER: "_TargetFinder | None" = None
_LOADED_FROM = "bundled"
_CHECKED_AT = 0.0
_STATE: dict[str, Any] = {"latest": None, "error": None, "checked_at": None}
_BG_STARTED = False
_AUTO_DONE = False


def target_dir() -> Path:
    return engines.engine_dir(ENGINE)


def _version_file() -> Path:
    return target_dir() / ".version"


def _marker() -> Path:
    return engines.marker(ENGINE)


def _ver_tuple(value: Any) -> tuple[int, ...]:
    parts = re.findall(r"\d+", str(value or ""))
    return tuple(int(p) for p in parts[:6]) or (0,)


def _parse_installed_version() -> str | None:
    try:
        text = _version_file().read_text(encoding="utf-8").strip()
    except OSError:
        text = ""
    return text or None


def _detect_bundled_version() -> str:
    """Версия yt-dlp из бандла/окружения — определяется до установки finder'а."""
    try:
        from importlib import metadata
        return metadata.version("yt-dlp")
    except Exception:  # noqa: BLE001
        pass
    try:
        mod = importlib.import_module("yt_dlp.version")
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        return "unknown"


BUNDLED_VERSION = _detect_bundled_version()


class _TargetFinder(importlib.abc.MetaPathFinder):
    """Ищет `yt_dlp` и его подмодули в каталоге обновления."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.pkg_dir = root / "yt_dlp"

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):  # noqa: ANN401
        if fullname != "yt_dlp" and not fullname.startswith("yt_dlp."):
            return None
        search = [str(self.root)] if fullname == "yt_dlp" else (path or [str(self.pkg_dir)])
        return importlib.machinery.PathFinder.find_spec(fullname, search)


def _module_version(mod: Any) -> str:
    """Версия импортированного пакета yt_dlp (__version__ лежит в yt_dlp.version)."""
    v = getattr(mod, "__version__", None)
    if v:
        return str(v)
    try:
        vm = sys.modules.get("yt_dlp.version") or importlib.import_module("yt_dlp.version")
        return str(getattr(vm, "__version__", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def installed_version() -> str | None:
    """Версия установленного в data/engines/ytdlp обновления (или None)."""
    if not _marker().is_file():
        return None
    version = _parse_installed_version()
    if version:
        return version
    vf = target_dir() / "yt_dlp" / "version.py"
    try:
        m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)", vf.read_text(encoding="utf-8"))
        return m.group(1) if m else None
    except OSError:
        return None


def current_version() -> str:
    return installed_version() or BUNDLED_VERSION


def _validated_version(value: str) -> str:
    value = str(value or "").strip()
    if not re.fullmatch(r"[0-9][0-9A-Za-z.+!-]{0,40}", value):
        raise ValueError("Некорректная версия yt-dlp с PyPI.")
    return value


def _install_finder() -> None:
    global _FINDER
    if _FINDER is not None or installed_version() is None:
        return
    finder = _TargetFinder(target_dir())
    sys.meta_path.insert(0, finder)
    _FINDER = finder


def load_ytdlp(force_reload: bool = False) -> Any:
    """Импортирует yt-dlp, отдавая приоритет обновлённой версии из data/engines/ytdlp."""
    global _LOADED_FROM
    with _LOCK:
        has_update = installed_version() is not None and (target_dir() / "yt_dlp").is_dir()
        if has_update:
            _install_finder()
        loaded = sys.modules.get("yt_dlp")
        loaded_ver = _module_version(loaded) if loaded is not None else None
        need_switch = has_update and (force_reload or loaded is None or loaded_ver != installed_version()
                                      or _LOADED_FROM != "updated")
        if need_switch:
            for name in [n for n in sys.modules if n == "yt_dlp" or n.startswith("yt_dlp.")]:
                sys.modules.pop(name, None)
            importlib.invalidate_caches()
        mod = importlib.import_module("yt_dlp")
        if has_update:
            _LOADED_FROM = "updated"
        elif _LOADED_FROM != "bundled":
            _LOADED_FROM = "bundled"
        return mod


def fetch_latest(timeout: float = 6.0) -> str:
    """Узнаёт последнюю версию yt-dlp на PyPI."""
    req = urllib.request.Request(PYPI_JSON_URL, headers={"User-Agent": "shorts-cutter/ytdlp-updater"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return _validated_version(str((data.get("info") or {}).get("version") or ""))


def check_update(timeout: float = 6.0) -> dict[str, Any]:
    """Проверяет наличие новой версии yt-dlp (сеть; при ошибке не падает)."""
    global _CHECKED_AT
    state: dict[str, Any] = {
        "latest": None,
        "update_available": False,
        "error": None,
        "checked_at": None,
        "auto_update": config.YTDLP_AUTO_UPDATE,
    }
    state.update(_status_payload())
    try:
        latest = fetch_latest(timeout=timeout)
        state["latest"] = latest
        state["update_available"] = _ver_tuple(latest) > _ver_tuple(state["current"])
        state["checked_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception as exc:  # noqa: BLE001
        state["error"] = str(exc)[:300]
    with _LOCK:
        _CHECKED_AT = time.monotonic()
        _STATE.update({k: state[k] for k in ("latest", "error", "checked_at")})
    return state


def loaded_version() -> str | None:
    """Реально импортированная версия yt-dlp (с учётом data/engines/ytdlp)."""
    try:
        mod = load_ytdlp()
        return _module_version(mod) or None
    except Exception:  # noqa: BLE001
        return None


def _status_payload() -> dict[str, Any]:
    loaded = loaded_version()
    installed = installed_version()
    src = "updated" if (loaded and installed and loaded == installed) else "bundled"
    return {
        "bundled": BUNDLED_VERSION,
        "installed": installed,
        "current": installed or BUNDLED_VERSION,
        "loaded": loaded,
        "source": src,
    }


def status(remote: bool = False, timeout: float = 6.0) -> dict[str, Any]:
    if remote:
        return check_update(timeout=timeout)
    state: dict[str, Any] = _status_payload()
    state.update({
        "latest": _STATE.get("latest"),
        "update_available": False,
        "error": _STATE.get("error"),
        "checked_at": _STATE.get("checked_at"),
        "auto_update": config.YTDLP_AUTO_UPDATE,
    })
    if state["latest"]:
        state["update_available"] = _ver_tuple(state["latest"]) > _ver_tuple(state["current"])
    return state


def update(progress: ProgressCb | None = None, target_version: str | None = None) -> dict[str, Any]:
    """Ставит свежий yt-dlp в data/engines/ytdlp и переключает импорт на него."""
    with _LOCK:
        return _update_locked(progress, target_version)


def _update_locked(progress: ProgressCb | None = None, target_version: str | None = None) -> dict[str, Any]:
    from . import deps  # поздний импорт: deps тянет whisper_onnx/transcribe

    if progress:
        progress("проверяю доступные версии yt-dlp…", 5.0)
    latest = _validated_version(target_version) if target_version else fetch_latest()
    if _ver_tuple(latest) <= _ver_tuple(current_version()):
        info = status(remote=False)
        info.update({"updated": False, "latest": latest, "update_available": False})
        if progress:
            progress(f"yt-dlp уже актуален ({current_version()})", 100.0)
        return info
    target = target_dir()
    if progress:
        progress(f"устанавливаю yt-dlp {latest} в data/engines/{ENGINE}…", 20.0)
    staging = target.with_name(target.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        deps._pip_install_to(staging, [f"yt-dlp=={latest}"], progress, "yt-dlp")
        if not (staging / "yt_dlp").is_dir():
            raise RuntimeError("pip не создал пакет yt_dlp во временной папке.")
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        staging.replace(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    target.mkdir(parents=True, exist_ok=True)
    _version_file().write_text(latest, encoding="utf-8")
    _marker().write_text("ok", encoding="utf-8")
    if progress:
        progress("переключаю импорт на обновлённый yt-dlp…", 90.0)
    mod = load_ytdlp(force_reload=True)
    actual = _module_version(mod) or current_version()
    if _ver_tuple(actual) != _ver_tuple(latest):
        raise RuntimeError(f"обновление установлено, но загрузилась версия {actual} вместо {latest}.")
    info = status(remote=False)
    info.update({"updated": True, "loaded": actual})
    if progress:
        progress(f"yt-dlp обновлён до {actual}", 100.0)
    return info


def auto_update_if_available(progress: ProgressCb | None = None) -> dict[str, Any]:
    """Фоновая проверка: если на PyPI новее — тихо обновляет; ошибки не критичны.

    Сеть опрашивается не чаще одного раза за процесс (при первом скачивании/старте).
    """
    global _AUTO_DONE
    if not config.YTDLP_AUTO_UPDATE or _AUTO_DONE:
        return status(remote=False)
    _AUTO_DONE = True
    try:
        info = check_update(timeout=5.0)
    except Exception:  # noqa: BLE001
        return status(remote=False)
    if not info.get("update_available") or not info.get("latest"):
        return info
    try:
        return update(progress, target_version=info["latest"])
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"автообновление не удалось: {exc}"[:300]
        return info


def start_background_check(delay: float = 2.0) -> None:
    """Запускает однократную фоновую проверку/обновление при старте сервера."""
    global _BG_STARTED
    if not config.YTDLP_AUTO_UPDATE or _BG_STARTED:
        return
    _BG_STARTED = True

    def _run() -> None:
        time.sleep(max(0.0, delay))
        auto_update_if_available()

    threading.Thread(target=_run, name="ytdlp-autoupdate", daemon=True).start()


def reset_state_for_tests() -> None:
    global _FINDER, _LOADED_FROM, _CHECKED_AT, _BG_STARTED, _AUTO_DONE
    with _LOCK:
        if _FINDER is not None and _FINDER in sys.meta_path:
            sys.meta_path.remove(_FINDER)
        _FINDER = None
        _LOADED_FROM = "bundled"
        _CHECKED_AT = 0.0
        _BG_STARTED = False
        _AUTO_DONE = False
        _STATE.update({"latest": None, "error": None, "checked_at": None})
