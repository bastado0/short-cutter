"""Проверка и установка внешних зависимостей: ffmpeg/ffprobe и faster-whisper (пакет + модель).

Используется диалогом при запуске интерфейса: если чего-то не хватает, пользователю
предлагается скачать недостающее в фоне (задача `deps` в очереди jobs).
ffmpeg распаковывается в data/tools/ffmpeg/bin, модель Whisper — в data/models/whisper.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

from . import config, transcribe

ProgressCb = Callable[[str, float | None], None]

COMPONENT_IDS = ("ffmpeg", "whisper")
PIP_PACKAGE = "faster-whisper"
FFMPEG_SIZE_TEXT = "≈100 МБ"
WHISPER_MODEL_SIZES = {
    "tiny": "≈75 МБ",
    "tiny.en": "≈75 МБ",
    "base": "≈145 МБ",
    "base.en": "≈145 МБ",
    "small": "≈460 МБ",
    "small.en": "≈460 МБ",
    "medium": "≈1.5 ГБ",
    "medium.en": "≈1.5 ГБ",
    "large-v1": "≈3 ГБ",
    "large-v2": "≈3 ГБ",
    "large-v3": "≈3 ГБ",
}


# ---------------------------------------------------------------------------
# Проверка
# ---------------------------------------------------------------------------
def _no_window_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0


def _check_exe(path: str | Path, args: tuple[str, ...] = ("-version",)) -> tuple[bool, str]:
    """Запускает исполняемый файл с -version; возвращает (ok, первая строка вывода или ошибка)."""
    try:
        proc = subprocess.run(
            [str(path), *args], capture_output=True, text=True, timeout=10,
            creationflags=_no_window_flags(), encoding="utf-8", errors="replace",
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    lines = (proc.stdout or proc.stderr or "").strip().splitlines()
    line = lines[0].strip() if lines else ""
    if proc.returncode != 0:
        return False, line or f"код выхода {proc.returncode}"
    return True, line


def ffmpeg_status() -> dict[str, Any]:
    """Наличие и работоспособность ffmpeg + ffprobe."""
    try:
        ff = config.ffmpeg_path()
        ok, info = _check_exe(ff)
        if not ok:
            return {"ok": False, "ffmpeg": ff, "ffprobe": None, "version": None,
                    "error": f"ffmpeg найден ({ff}), но не запускается: {info}"}
        probe = config.ffprobe_path()
        pok, pinfo = _check_exe(probe)
        if not pok:
            return {"ok": False, "ffmpeg": ff, "ffprobe": probe, "version": None,
                    "error": f"ffprobe найден ({probe}), но не запускается: {pinfo}"}
        return {"ok": True, "ffmpeg": ff, "ffprobe": probe, "version": info, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "ffmpeg": None, "ffprobe": None, "version": None,
                "error": str(exc) or f"{type(exc).__name__}: {exc}"}


def _whisper_package_installed() -> bool:
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        return False


def _pip_available() -> bool:
    try:
        return importlib.util.find_spec("pip") is not None
    except (ImportError, ValueError):
        return False


def whisper_package_status() -> dict[str, Any]:
    installed = _whisper_package_installed()
    return {
        "ok": installed,
        "error": None if installed else f"Python-пакет {PIP_PACKAGE} не установлен.",
    }


def _model_is_pathlike(model: str) -> bool:
    return "/" in model or "\\" in model or bool(Path(model).drive)


def whisper_model_status(model_name: str | None = None) -> dict[str, Any]:
    """Наличие локальной модели Whisper для config.WHISPER_MODEL."""
    model = (model_name or config.WHISPER_MODEL or "medium").strip()
    if transcribe._looks_like_dir(model):
        path = str(Path(model).resolve())
        return {"ok": True, "model": model, "path": path, "error": None}
    local = transcribe.local_model_dir(model)
    present = (local / "model.bin").exists() and (local / "config.json").exists()
    return {
        "ok": present,
        "model": model,
        "path": str(local),
        "error": None if present else f"Модель Whisper «{model}» не скачана.",
    }


def check_dependencies() -> dict[str, Any]:
    """Полный отчёт для UI: что готово, чего не хватает и можно ли скачать автоматически."""
    ff = ffmpeg_status()
    pkg = whisper_package_status()
    mdl = whisper_model_status()
    whisper_ok = bool(pkg["ok"] and mdl["ok"])
    model_is_path = _model_is_pathlike(mdl["model"])
    model_size = WHISPER_MODEL_SIZES.get(mdl["model"], "≈1.5 ГБ") if not model_is_path else ""

    if ff["ok"]:
        ff_detail = f"ffmpeg и ffprobe найдены: {ff['ffmpeg']}"
    else:
        ff_detail = ff.get("error") or "ffmpeg/ffprobe не найдены."
        if os.name == "nt":
            ff_detail += f" Можно скачать автоматически ({FFMPEG_SIZE_TEXT}) в папку данных."
        else:
            ff_detail += " Автоматическая загрузка доступна только в Windows; установите ffmpeg вручную."

    w_parts: list[str] = []
    w_size: list[str] = []
    if not pkg["ok"]:
        w_parts.append("Не установлен Python-пакет faster-whisper.")
        w_size.append("пакет ≈60 МБ")
    if not mdl["ok"]:
        if model_is_path:
            w_parts.append(f"Модель Whisper по пути «{mdl['model']}» не найдена — укажите корректный путь в WHISPER_MODEL.")
        else:
            w_parts.append(f"Не скачана модель «{mdl['model']}» ({model_size}).")
            w_size.append(f"модель {model_size}")
    if whisper_ok:
        w_detail = f"Пакет установлен, модель «{mdl['model']}» на диске."
    else:
        w_detail = " ".join(w_parts)

    can_install_whisper = bool(
        (pkg["ok"] or _pip_available()) and not (model_is_path and not mdl["ok"])
    )
    manual_whisper = None
    if not whisper_ok and not pkg["ok"] and not _pip_available():
        manual_whisper = f"{Path(sys.executable).name} -m pip install {PIP_PACKAGE}"
    if not whisper_ok and model_is_path and not mdl["ok"]:
        manual_whisper = "скачайте модель вручную и укажите путь в WHISPER_MODEL"

    components = [
        {
            "id": "ffmpeg",
            "title": "ffmpeg + ffprobe",
            "ok": bool(ff["ok"]),
            "detail": ff_detail,
            "size_text": "" if ff["ok"] else FFMPEG_SIZE_TEXT,
            "installable": bool(os.name == "nt"),
            "manual": None if ff["ok"] else "winget install Gyan.FFmpeg",
        },
        {
            "id": "whisper",
            "title": f"Whisper (faster-whisper), модель «{mdl['model']}»",
            "ok": whisper_ok,
            "package_ok": bool(pkg["ok"]),
            "model_ok": bool(mdl["ok"]),
            "detail": w_detail,
            "size_text": "" if whisper_ok else " + ".join(w_size),
            "installable": can_install_whisper,
            "manual": None if whisper_ok else manual_whisper,
        },
    ]
    whisper_info = {
        "ok": whisper_ok,
        "package_ok": bool(pkg["ok"]),
        "model_ok": bool(mdl["ok"]),
        "model": mdl["model"],
        "model_dir": mdl["path"],
        "error": "; ".join(x for x in (pkg["error"], mdl["error"]) if x) or None,
    }
    return {
        "ok": bool(ff["ok"] and whisper_ok),
        "components": components,
        "ffmpeg": ff,
        "whisper": whisper_info,
    }


def normalize_components(components: Any) -> list[str]:
    """Проверяет список идентификаторов компонентов (ffmpeg, whisper) и убирает дубли."""
    if components is None:
        return []
    if isinstance(components, str):
        components = [components]
    if not isinstance(components, (list, tuple, set)):
        raise ValueError("components должен быть списком: ffmpeg, whisper.")
    out: list[str] = []
    for raw in components:
        cid = str(raw or "").strip().lower()
        if cid not in COMPONENT_IDS:
            raise ValueError(f"Неизвестный компонент: {raw!r}. Доступно: {', '.join(COMPONENT_IDS)}.")
        if cid not in out:
            out.append(cid)
    return out


# ---------------------------------------------------------------------------
# Скачивание
# ---------------------------------------------------------------------------
def _pct(done: int, total: int) -> float | None:
    if total and total > 0:
        return max(0.0, min(100.0, 100.0 * float(done) / float(total)))
    return None


def _download_to_file(url: str, dest: Path, progress: ProgressCb | None = None,
                      message: str = "Скачиваю…") -> None:
    """Потоково скачивает url в dest (через .part), сообщая прогресс в процентах."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "shorts-cutter/1.0"})
    state = {"t": 0.0, "pct": None}

    def report(done: int, total: int, force: bool = False) -> None:
        if not progress:
            return
        now = time.monotonic()
        pct = _pct(done, total)
        ipct = int(pct) if pct is not None else None
        finished = bool(total and done >= total)
        if not force and not finished:
            if now - state["t"] < 0.5:
                return
            if ipct is not None and ipct == state["pct"]:
                return
        state["t"] = now
        state["pct"] = ipct
        progress(message, pct)

    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            report(0, total, force=True)
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                report(done, total)
            if total and done != total:
                raise RuntimeError(f"загрузка прервана: получено {done} из {total} байт")
            report(done, total, force=True)
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"сервер вернул HTTP {exc.code} ({url})") from exc
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)


def _pip_install_faster_whisper(progress: ProgressCb | None = None) -> None:
    """Ставит пакет faster-whisper через pip текущего интерпретатора."""
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", PIP_PACKAGE]
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", creationflags=_no_window_flags(),
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Не удалось запустить pip: {exc}") from exc
    lines: list[str] = []
    last_t = 0.0
    assert proc.stdout is not None
    for line in proc.stdout:
        text = line.strip()
        if not text:
            continue
        lines.append(text)
        if len(lines) > 12:
            lines = lines[-12:]
        now = time.monotonic()
        if progress and now - last_t >= 0.7:
            last_t = now
            progress(f"Устанавливаю {PIP_PACKAGE} (pip): {text[:120]}", None)
    code = proc.wait()
    importlib.invalidate_caches()
    if code != 0 or not _whisper_package_installed():
        tail = "\n".join(lines[-6:]) or f"код выхода {code}"
        raise RuntimeError(f"pip не смог установить {PIP_PACKAGE}:\n{tail}")


def _model_file_progress(progress: ProgressCb | None, model: str, title: str):
    if not progress:
        return None
    states: dict[str, tuple[float, int | None]] = {}

    def cb(name: str, done: int, total: int) -> None:
        now = time.monotonic()
        pct = _pct(done, total)
        ipct = int(pct) if pct is not None else None
        finished = bool(total and done >= total)
        last_t, last_ipct = states.get(name, (0.0, None))
        if not finished and now - last_t < 0.5:
            return
        if ipct is not None and ipct == last_ipct and not finished:
            return
        states[name] = (now, ipct)
        progress(f"Скачиваю модель Whisper «{model}» ({title}): {name}", pct)

    return cb


def _download_whisper_model(model: str, progress: ProgressCb | None = None,
                            sources: tuple[str, ...] = ("modelscope", "huggingface")) -> Path:
    """Скачивает модель Whisper: сначала зеркало ModelScope, затем Hugging Face."""
    model = (model or "").strip()
    if not model:
        raise RuntimeError("Не задано имя модели Whisper (WHISPER_MODEL).")
    if _model_is_pathlike(model):
        raise RuntimeError(
            "WHISPER_MODEL задан путём к папке — автоматическая загрузка невозможна; "
            "укажите имя модели (например, medium) или положите файлы модели вручную."
        )
    errors: list[str] = []
    for source in sources:
        title = "зеркало ModelScope" if source == "modelscope" else "Hugging Face"
        if progress:
            progress(f"Скачиваю модель Whisper «{model}» ({title})…", 0)
        try:
            transcribe.download_model(
                model, source=source, file_progress=_model_file_progress(progress, model, title)
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{title}: {exc}")
            if progress:
                progress(f"Не удалось скачать модель с {title}: {exc}", None)
            continue
        local = transcribe.local_model_dir(model)
        if (local / "model.bin").exists() and (local / "config.json").exists():
            return local
        errors.append(f"{title}: файлы модели неполные")
    raise RuntimeError("Не удалось скачать модель Whisper «" + model + "»:\n" + "\n".join(errors))


# ---------------------------------------------------------------------------
# Установка
# ---------------------------------------------------------------------------
def install_ffmpeg(progress: ProgressCb | None = None) -> dict[str, Any]:
    """Скачивает сборку ffmpeg (Windows, gyan.dev) и распаковывает ffmpeg.exe + ffprobe.exe."""
    def report(msg: str, pct: float | None = None) -> None:
        if progress:
            progress(msg, pct)

    st = ffmpeg_status()
    if st["ok"]:
        return st
    if os.name != "nt":
        raise RuntimeError(
            "Автоматическая установка ffmpeg поддерживается только в Windows. "
            "Установите ffmpeg вручную (например, sudo apt install ffmpeg)."
        )
    report("Скачиваю ffmpeg…", 0)
    target_dir = Path(config.FFMPEG_INSTALL_DIR)
    bin_dir = target_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "ffmpeg-download.zip"
    try:
        _download_to_file(
            config.FFMPEG_DOWNLOAD_URL, zip_path, progress,
            f"Скачиваю ffmpeg (архив {FFMPEG_SIZE_TEXT})…",
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Не удалось скачать ffmpeg с {config.FFMPEG_DOWNLOAD_URL}: {exc}") from exc

    report("Распаковываю ffmpeg…", 99)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = {name.replace("\\", "/").lower(): name for name in zf.namelist()}
            for exe in ("ffmpeg.exe", "ffprobe.exe"):
                member = None
                for low, orig in members.items():
                    if low == f"bin/{exe}" or low.endswith(f"/bin/{exe}"):
                        member = orig
                        break
                if not member:
                    raise RuntimeError(f"в скачанном архиве ffmpeg не найден {exe}")
                dest = bin_dir / exe
                tmp = dest.with_name(dest.name + ".part")
                with zf.open(member) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                tmp.replace(dest)
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Не удалось распаковать архив ffmpeg: {exc}") from exc
    finally:
        zip_path.unlink(missing_ok=True)

    report("Проверяю ffmpeg…", 99)
    st = ffmpeg_status()
    if not st["ok"]:
        raise RuntimeError(f"ffmpeg скачан в {bin_dir}, но не работает: {st.get('error') or 'неизвестная ошибка'}")
    report("ffmpeg готов", 100)
    return st


def install_whisper(progress: ProgressCb | None = None) -> dict[str, Any]:
    """Доустанавливает пакет faster-whisper (pip) и скачивает модель Whisper, если их нет."""
    def report(msg: str, pct: float | None = None) -> None:
        if progress:
            progress(msg, pct)

    if not _whisper_package_installed():
        report(f"Устанавливаю пакет {PIP_PACKAGE} (pip)…", None)
        _pip_install_faster_whisper(progress)
        report("Пакет faster-whisper установлен", None)
    mdl = whisper_model_status()
    if not mdl["ok"]:
        report(f"Скачиваю модель Whisper «{mdl['model']}»…", 0)
        _download_whisper_model(mdl["model"], progress)
    full = check_dependencies()
    if not full["whisper"]["ok"]:
        raise RuntimeError("Whisper не готов после установки: " + (full["whisper"].get("error") or "неизвестная ошибка"))
    report("Whisper готов", 100)
    return full["whisper"]


def install_dependencies(components: Any, progress: ProgressCb | None = None) -> dict[str, Any]:
    """Устанавливает выбранные компоненты (ffmpeg, whisper); возвращает отчёт и итоговый статус."""
    ids = normalize_components(components)
    if not ids:
        raise ValueError("Не выбрано, что скачивать.")
    config.ensure_dirs()

    def report(msg: str, pct: float | None = None) -> None:
        if progress:
            progress(msg, pct)

    before = check_dependencies()
    by_id = {c["id"]: c for c in before["components"]}
    installed: list[str] = []
    for cid in ids:
        if by_id.get(cid, {}).get("ok"):
            continue
        if cid == "ffmpeg":
            report("Устанавливаю ffmpeg…", None)
            install_ffmpeg(progress)
            installed.append(cid)
        elif cid == "whisper":
            report("Устанавливаю Whisper…", None)
            install_whisper(progress)
            installed.append(cid)
    after = check_dependencies()
    report("Готово", 100)
    return {"installed": installed, "ok": after["ok"], "status": after}
