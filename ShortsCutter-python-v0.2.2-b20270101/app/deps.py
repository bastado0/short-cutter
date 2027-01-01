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

from . import config, engines, gpu, transcribe, whisper_onnx

ProgressCb = Callable[[str, float | None], None]

ENGINES = ("cuda", "directml", "cpu")
WHISPER_COMPONENT_IDS = tuple(f"whisper_{e}" for e in ENGINES)
COMPONENT_IDS = ("ffmpeg",) + WHISPER_COMPONENT_IDS
ENGINE_TITLES = {
    "cuda": "Whisper для NVIDIA (CUDA)",
    "directml": "Whisper для AMD (DirectML)",
    "cpu": "Whisper (CPU)",
}
PIP_PACKAGE = "faster-whisper==1.2.1"
# Версии закреплены (вариант A): проверены на Python 3.12 / Windows x64.
CUDA_PIP_PACKAGES = (
    "faster-whisper==1.2.1",
    "nvidia-cublas-cu12==12.9.2.10",
    "nvidia-cudnn-cu12==9.29.0.40",
    "nvidia-cuda-nvrtc-cu12==12.9.86",
    "nvidia-cuda-runtime-cu12==12.9.79",
)
CPU_PIP_PACKAGES = ("faster-whisper==1.2.1", "onnxruntime==1.32.0")
DIRECTML_PIP_PACKAGES = ("onnxruntime-directml==1.24.4", "tokenizers==0.23.3", "numpy==2.5.5")
FFMPEG_SIZE_TEXT = "≈100 МБ"
_DML_READY: bool | None = None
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


def configured_engine() -> str:
    """Движок Whisper под текущее устройство: cuda (NVIDIA) / directml (AMD) / cpu."""
    device = (config.WHISPER_DEVICE or "auto").strip().lower()
    if device in ENGINES:
        return device
    rec = gpu.detect().get("recommended_device") or "cpu"
    return rec if rec in ENGINES else "cpu"


def whisper_component_id(engine: str | None = None) -> str:
    return f"whisper_{engine or configured_engine()}"


def engine_packages(engine: str) -> tuple[str, ...]:
    if engine == "directml":
        return DIRECTML_PIP_PACKAGES
    if engine == "cuda":
        return CUDA_PIP_PACKAGES
    return CPU_PIP_PACKAGES


def _find_pkg(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _directml_runtime_ready() -> bool:
    """Установлен ли onnxruntime с провайдером DirectML (пакет onnxruntime-directml)."""
    global _DML_READY
    if config.is_frozen():
        return engines.is_installed("directml")
    if _DML_READY is not None:
        return _DML_READY
    try:
        import onnxruntime as ort
        _DML_READY = "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:  # noqa: BLE001
        _DML_READY = False
    return _DML_READY


def reset_runtime_cache() -> None:
    global _DML_READY
    _DML_READY = None
    try:
        whisper_onnx.clear_cache()
    except Exception:  # noqa: BLE001
        pass


def _whisper_package_installed(engine: str | None = None) -> bool:
    eng = engine or configured_engine()
    if config.is_frozen():
        # в portable/exe движки лежат в data/engines/<engine> и отмечаются файлом .installed
        return engines.is_installed(eng)
    if eng == "directml":
        return _directml_runtime_ready()
    if not _find_pkg("faster_whisper"):
        return False
    if eng == "cuda":
        return _find_pkg("nvidia.cublas") and _find_pkg("nvidia.cudnn")
    return True


def _pip_available() -> bool:
    if config.is_frozen():
        return True  # в portable/exe pip встроен в бандл
    return _find_pkg("pip")


def whisper_package_status(engine: str | None = None) -> dict[str, Any]:
    eng = engine or configured_engine()
    installed = _whisper_package_installed(eng)
    pkg_label = "onnxruntime-directml" if eng == "directml" else PIP_PACKAGE
    return {
        "ok": installed,
        "engine": eng,
        "error": None if installed else f"Не установлен пакет {pkg_label} для движка {eng}.",
    }


def _model_is_pathlike(model: str) -> bool:
    return "/" in model or "\\" in model or bool(Path(model).drive)


def whisper_model_status(model_name: str | None = None, engine: str | None = None) -> dict[str, Any]:
    """Наличие локальной модели Whisper для config.WHISPER_MODEL и выбранного движка."""
    eng = engine or configured_engine()
    model = (model_name or config.WHISPER_MODEL or "medium").strip()
    if eng == "directml":
        if _model_is_pathlike(model) and Path(model).is_dir():
            files = whisper_onnx.model_files(Path(model))
            present = all(files[k] is not None for k in ("encoder", "decoder", "tokenizer", "config"))
            key = Path(model).name.replace("onnx-", "")
            return {
                "ok": present, "model": model, "path": str(Path(model).resolve()), "engine": eng,
                "size_text": whisper_onnx.ONNX_MODEL_SIZES.get(key, ""),
                "error": None if present else f"ONNX-модель Whisper по пути «{model}» не найдена.",
            }
        st = whisper_onnx.model_status(model)
        st["engine"] = eng
        return st
    if transcribe._looks_like_dir(model):
        path = str(Path(model).resolve())
        return {"ok": True, "model": model, "path": path, "engine": eng, "size_text": "", "error": None}
    local = transcribe.local_model_dir(model)
    present = (local / "model.bin").exists() and (local / "config.json").exists()
    return {
        "ok": present,
        "model": model,
        "path": str(local),
        "engine": eng,
        "size_text": WHISPER_MODEL_SIZES.get(model, "≈1.5 ГБ"),
        "error": None if present else f"Модель Whisper «{model}» не скачана.",
    }


def check_dependencies() -> dict[str, Any]:
    """Полный отчёт для UI: что готово, чего не хватает и можно ли скачать автоматически.

    Компонент Whisper зависит от движка под видеокарту: whisper_cuda / whisper_directml / whisper_cpu.
    """
    ff = ffmpeg_status()
    engine = configured_engine()
    comp_id = whisper_component_id(engine)
    pkg = whisper_package_status(engine)
    mdl = whisper_model_status(engine=engine)
    whisper_ok = bool(pkg["ok"] and mdl["ok"])
    model_is_path = _model_is_pathlike(mdl["model"])
    if engine == "directml":
        model_size = mdl.get("size_text") or whisper_onnx.ONNX_MODEL_SIZES.get(mdl["model"], "≈240 МБ")
        pkg_size = "пакет ≈25 МБ"
        pkg_label = "onnxruntime-directml"
    else:
        model_size = WHISPER_MODEL_SIZES.get(mdl["model"], "≈1.5 ГБ") if not model_is_path else ""
        pkg_size = "пакет + CUDA ≈1 ГБ" if engine == "cuda" else "пакет ≈60 МБ"
        pkg_label = PIP_PACKAGE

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
        if engine == "directml":
            w_parts.append("Не установлен пакет onnxruntime-directml (движок DirectML).")
        else:
            w_parts.append("Не установлен Python-пакет faster-whisper.")
        w_size.append(pkg_size)
    if not mdl["ok"]:
        if model_is_path:
            w_parts.append(f"Модель Whisper по пути «{mdl['model']}» не найдена — укажите корректный путь в WHISPER_MODEL.")
        elif engine == "directml":
            w_parts.append(f"Не скачана ONNX-модель «{mdl['model']}» ({model_size}).")
            w_size.append(f"модель {model_size}")
        else:
            w_parts.append(f"Не скачана модель «{mdl['model']}» ({model_size}).")
            w_size.append(f"модель {model_size}")
    if whisper_ok:
        w_detail = f"Пакет {pkg_label} установлен, модель «{mdl['model']}» на диске."
    else:
        w_detail = " ".join(w_parts)

    can_install_whisper = bool(
        (pkg["ok"] or _pip_available()) and not (model_is_path and not mdl["ok"])
    )
    manual_whisper = None
    if not whisper_ok and not pkg["ok"] and not _pip_available():
        manual_whisper = f"{Path(sys.executable).name} -m pip install {pkg_label}"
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
            "id": comp_id,
            "engine": engine,
            "title": f"{ENGINE_TITLES.get(engine, 'Whisper')}, модель «{mdl['model']}»",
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
        "engine": engine,
        "component_id": comp_id,
        "package_ok": bool(pkg["ok"]),
        "model_ok": bool(mdl["ok"]),
        "model": mdl["model"],
        "model_dir": mdl["path"],
        "error": "; ".join(x for x in (pkg["error"], mdl["error"]) if x) or None,
    }
    return {
        "ok": bool(ff["ok"] and whisper_ok),
        "engine": engine,
        "components": components,
        "ffmpeg": ff,
        "whisper": whisper_info,
        "gpu": gpu.detect(),
    }


def normalize_components(components: Any) -> list[str]:
    """Проверяет список идентификаторов компонентов и убирает дубли.

    Допустимы: ffmpeg, whisper_cuda, whisper_directml, whisper_cpu; старый алиас «whisper»
    заменяется на компонент текущего движка (по видеокарте/настройке устройства).
    """
    if components is None:
        return []
    if isinstance(components, str):
        components = [components]
    if not isinstance(components, (list, tuple, set)):
        raise ValueError("components должен быть списком: " + ", ".join(COMPONENT_IDS) + ".")
    out: list[str] = []
    for raw in components:
        cid = str(raw or "").strip().lower()
        if cid == "whisper":
            cid = whisper_component_id()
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


def _pip_install(packages: tuple[str, ...] | list[str], progress: ProgressCb | None = None,
                 label: str = "") -> None:
    """Ставит pip-пакеты в текущее окружение (стримя хвост вывода в прогресс)."""
    pkgs = list(packages)
    title = label or pkgs[0]
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", *pkgs]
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
            progress(f"Устанавливаю {title} (pip): {text[:120]}", None)
    code = proc.wait()
    importlib.invalidate_caches()
    if code != 0:
        tail = "\n".join(lines[-6:]) or f"код выхода {code}"
        raise RuntimeError(f"pip не смог установить {', '.join(pkgs)}:\n{tail}")


def _pip_install_faster_whisper(progress: ProgressCb | None = None) -> None:
    """Совместимость: установка faster-whisper (движки cuda/cpu)."""
    _pip_install([PIP_PACKAGE], progress, PIP_PACKAGE)


def _pip_install_to(target: Path, packages: tuple[str, ...] | list[str],
                    progress: ProgressCb | None = None, label: str = "") -> None:
    """Portable/exe-режим: ставит пакеты встроенным pip в отдельную папку (--target)."""
    pkgs = list(packages)
    title = label or pkgs[0]
    target.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(f"Устанавливаю {title} в папку движка ({', '.join(pkgs)})…", None)
    cmd = ["install", "--target", str(target), "--upgrade", "--disable-pip-version-check",
           "--no-input", *pkgs]
    try:
        from pip._internal.cli.main import main as pip_main
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("Встроенный pip недоступен в этой сборке: " + str(exc)) from exc
    try:
        code = int(pip_main(cmd) or 0)
    except SystemExit as exc:  # pip может завершиться через sys.exit
        code = int(exc.code or 0) if isinstance(exc.code, int) else 1
    importlib.invalidate_caches()
    if code != 0:
        raise RuntimeError(
            f"pip не смог установить {', '.join(pkgs)} в {target} (код {code}). "
            "Подробности — в data/desktop.log или в консоли."
        )


def _ensure_engine_packages(engine: str, progress: ProgressCb | None = None) -> None:
    """Доустанавливает pip-пакеты под движок: CUDA-библиотеки, onnxruntime-directml и т.п."""
    if _whisper_package_installed(engine):
        return
    label = "onnxruntime-directml" if engine == "directml" else PIP_PACKAGE
    if config.is_frozen():
        target = engines.engine_dir(engine)
        _pip_install_to(target, engine_packages(engine), progress, label)
        engines.marker(engine).write_text("ok", encoding="utf-8")
        engines.reset_cache()
        engines.activate(engine)
        reset_runtime_cache()
        return
    if not _pip_available():
        raise RuntimeError(
            f"pip недоступен: установите вручную {', '.join(engine_packages(engine))} "
            f"({Path(sys.executable).name} -m pip install {' '.join(engine_packages(engine))})."
        )
    if engine == "directml":
        # onnxruntime-directml и onnxruntime используют один модуль onnxruntime — ставим DML-сборку поверх
        _pip_install(DIRECTML_PIP_PACKAGES, progress, label)
    else:
        _pip_install(engine_packages(engine), progress, label)
    reset_runtime_cache()
    if not _whisper_package_installed(engine):
        if engine == "directml":
            raise RuntimeError("onnxruntime-directml установлен, но провайдер DmlExecutionProvider недоступен.")
        raise RuntimeError(f"pip установил {label}, но пакет не найден после установки.")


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


def _download_onnx_model(model: str, progress: ProgressCb | None = None) -> Path:
    """Скачивает ONNX-модель Whisper (ModelScope → Hugging Face → hf-mirror)."""
    model = (model or "").strip()
    if not model:
        raise RuntimeError("Не задано имя модели Whisper (WHISPER_MODEL).")
    if _model_is_pathlike(model):
        raise RuntimeError(
            "WHISPER_MODEL задан путём к папке — автоматическая загрузка ONNX-модели невозможна; "
            "укажите имя модели (например, small) или положите файлы модели вручную."
        )
    return whisper_onnx.download_model(model, progress=progress)


def install_whisper(progress: ProgressCb | None = None, engine: str | None = None) -> dict[str, Any]:
    """Доустанавливает пакеты движка (pip) и скачивает модель Whisper, если их нет."""
    eng = engine or configured_engine()

    def report(msg: str, pct: float | None = None) -> None:
        if progress:
            progress(msg, pct)

    if not _whisper_package_installed(eng):
        report(f"Устанавливаю пакеты движка {eng}: {', '.join(engine_packages(eng))}…", None)
        _ensure_engine_packages(eng, progress)
        report("Пакеты движка установлены", None)
    mdl = whisper_model_status(engine=eng)
    if not mdl["ok"]:
        report(f"Скачиваю модель Whisper «{mdl['model']}»…", 0)
        if eng == "directml":
            _download_onnx_model(mdl["model"], progress)
        else:
            _download_whisper_model(mdl["model"], progress)
    pkg = whisper_package_status(eng)
    mdl2 = whisper_model_status(engine=eng)
    if not (pkg["ok"] and mdl2["ok"]):
        err = "; ".join(x for x in (pkg.get("error"), mdl2.get("error")) if x) or "неизвестная ошибка"
        raise RuntimeError(f"Whisper ({eng}) не готов после установки: {err}")
    report("Whisper готов", 100)
    return {"ok": True, "engine": eng, "component_id": whisper_component_id(eng), "package_ok": True,
            "model_ok": True, "model": mdl2["model"], "model_dir": mdl2["path"], "error": None}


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
        elif cid.startswith("whisper_"):
            eng = cid.split("_", 1)[1]
            report(f"Устанавливаю Whisper ({eng})…", None)
            install_whisper(progress, engine=eng)
            installed.append(cid)
    after = check_dependencies()
    report("Готово", 100)
    return {"installed": installed, "ok": after["ok"], "status": after}
