"""Транскрибация через faster-whisper (CUDA на RTX 3050, с fallback на CPU)."""
from __future__ import annotations

import importlib
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import config, engines, gpu, whisper_onnx

_MODEL_CACHE: dict[tuple[str, str, str, int], Any] = {}
_ACTIVE: dict[str, str] = {}
_DLL_DIRS_REGISTERED: list[str] = []
_DLL_HANDLES: list[Any] = []

_MODEL_FILES = ("config.json", "tokenizer.json", "vocabulary.txt", "vocabulary.json", "model.bin")
_MIRROR_URL = "https://www.modelscope.cn/models/{repo}/resolve/master/{name}"
_HF_URL = "https://huggingface.co/{repo}/resolve/main/{name}"


def local_model_dir(model_name: str) -> Path:
    """Каталог локальной копии модели: data/models/whisper/<name> или faster-whisper-<name>."""
    base = config.MODEL_DIR / "whisper"
    for name in (model_name, f"faster-whisper-{model_name}"):
        cand = base / name
        if (cand / "model.bin").exists() and (cand / "config.json").exists():
            return cand
    return base / (model_name if "/" in model_name else f"faster-whisper-{model_name}")


def _looks_like_dir(model_name: str) -> bool:
    p = Path(model_name)
    return p.is_dir() and (p / "model.bin").exists()


def _repo_for(model_name: str) -> str:
    return model_name if "/" in model_name else f"Systran/faster-whisper-{model_name}"


def _download_file(url: str, dest: Path, progress=None) -> bool:
    """Скачивает файл; True при успехе (404 для необязательных файлов — False)."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "shorts-cutter/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    except urllib.error.HTTPError as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    if dest.exists():
        dest.unlink()
    tmp.replace(dest)
    return True


def download_model(model_name: str, source: str = "modelscope", progress=None, file_progress=None) -> Path:
    """Скачивает модель faster-whisper в локальный каталог (по умолчанию с зеркала ModelScope).

    HF в некоторых сетях недоступен/очень медленный — зеркало даёт резервный путь.
    progress(done, total) — байты текущего файла; file_progress(name, done, total) — то же + имя файла.
    """
    repo = _repo_for(model_name)
    target = local_model_dir(model_name)
    target.mkdir(parents=True, exist_ok=True)
    tpl = _MIRROR_URL if source == "modelscope" else _HF_URL
    for name in _MODEL_FILES:
        dest = target / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = tpl.format(repo=repo, name=name)

        def _on_bytes(done: int, total: int, _name: str = name) -> None:
            if progress:
                progress(done, total)
            if file_progress:
                file_progress(_name, done, total)

        try:
            ok = _download_file(url, dest, _on_bytes if (progress or file_progress) else None)
        except Exception:
            ok = False
        if not ok and name in ("config.json", "model.bin"):
            raise RuntimeError(f"Не удалось скачать {name} модели {repo} ({source})")
    if not (target / "model.bin").exists():
        raise RuntimeError(f"Модель {repo} не скачана: нет model.bin")
    return target


def ensure_model(model_name: str, progress=None) -> str:
    """Возвращает путь/имя для WhisperModel: локальная копия, иначе скачивает с зеркала."""
    if _looks_like_dir(model_name):
        return model_name
    local = local_model_dir(model_name)
    if (local / "model.bin").exists() and (local / "config.json").exists():
        return str(local)
    try:
        return str(download_model(model_name, progress=progress))
    except Exception as exc:  # noqa: BLE001
        print(f"[whisper] не удалось скачать модель с зеркала ({exc}); пробую Hugging Face…", file=sys.stderr, flush=True)
        return model_name


def _setup_cuda_dlls() -> None:
    """Добавляет DLL из pip-пакетов nvidia-cublas-cu12 / nvidia-cudnn-cu12 в путь загрузки."""
    if os.name != "nt" or _DLL_HANDLES:
        return
    dirs: list[str] = []
    for modname in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        # nvidia-* — namespace-пакеты: у них нет __file__, только __path__
        bases: list[Path] = []
        if getattr(mod, "__file__", None):
            bases.append(Path(mod.__file__).resolve().parent)
        for p in list(getattr(mod, "__path__", []) or []):
            bases.append(Path(p))
        for base in bases:
            for sub in ("bin", "lib"):
                p = base / sub
                if p.is_dir() and str(p) not in dirs:
                    dirs.append(str(p))
    for d in dirs:
        try:
            handle = os.add_dll_directory(d)
            _DLL_HANDLES.append(handle)  # держим ссылку, иначе каталог перестаёт действовать
        except (OSError, AttributeError):
            pass
    if dirs:
        current = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(dirs + [current])
    _DLL_DIRS_REGISTERED[:] = dirs


def _cuda_device_count() -> int:
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def active_engine() -> str:
    """Движок Whisper под настройку устройства и видеокарту: cuda | directml | cpu."""
    want = (config.WHISPER_DEVICE or "auto").strip().lower()
    if want in ("cuda", "directml", "cpu"):
        return want
    rec = gpu.detect().get("recommended_device") or "cpu"
    return rec if rec in ("cuda", "directml", "cpu") else "cpu"


def clear_model_cache() -> None:
    """Сбрасывает кеш загруженных моделей (после смены модели/устройства/режима производительности)."""
    _MODEL_CACHE.clear()
    _ACTIVE.clear()
    try:
        whisper_onnx.clear_cache()
    except Exception:  # noqa: BLE001
        pass


def load_model() -> tuple[Any, dict[str, str]]:
    """Загружает (и кеширует) WhisperModel. Возвращает (model, backend_info)."""
    if active_engine() == "directml":
        return whisper_onnx.load_model(model_name=config.WHISPER_MODEL, prefer="directml")
    engines.activate(active_engine())
    _setup_cuda_dlls()
    model_name = config.WHISPER_MODEL
    want = (config.WHISPER_DEVICE or "auto").lower()
    cpu_threads = config.performance_threads()
    attempts: list[tuple[str, str]] = []
    if want == "cpu":
        attempts = [("cpu", config.WHISPER_COMPUTE or "int8")]
    elif want == "cuda":
        attempts = [("cuda", config.WHISPER_COMPUTE or "float16"), ("cpu", "int8")]
    else:
        if _cuda_device_count() > 0:
            attempts = [("cuda", config.WHISPER_COMPUTE or "float16"), ("cpu", "int8")]
        else:
            attempts = [("cpu", config.WHISPER_COMPUTE or "int8")]

    model_source = ensure_model(model_name)
    errors: list[str] = []
    for device, compute in attempts:
        key = (model_source, device, compute, cpu_threads)
        if key in _MODEL_CACHE:
            _ACTIVE.update({"device": device, "compute_type": compute, "model": model_name})
            return _MODEL_CACHE[key], {"model": model_name, "device": device, "compute_type": compute}
        try:
            from faster_whisper import WhisperModel
            print(f"[whisper] загружаю модель {model_name} на {device}/{compute} (потоков CPU: {cpu_threads})…", flush=True)
            model = WhisperModel(
                model_source,
                device=device,
                compute_type=compute,
                cpu_threads=cpu_threads,
                num_workers=1,
                download_root=str(config.MODEL_DIR / "whisper"),
            )
            _MODEL_CACHE[key] = model
            _ACTIVE.update({"device": device, "compute_type": compute, "model": model_name})
            return model, {"model": model_name, "device": device, "compute_type": compute}
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{device}/{compute}: {type(exc).__name__}: {exc}")
            print(f"[whisper] не удалось загрузить на {device}/{compute}: {exc}", file=sys.stderr, flush=True)
    raise RuntimeError("Не удалось загрузить Whisper:\n" + "\n".join(errors))


def _run(model: Any, audio: Any, vad: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    segments, info = model.transcribe(
        audio,
        language=config.whisper_language(),
        beam_size=5,
        word_timestamps=True,
        vad_filter=vad,
        vad_parameters={"min_silence_duration_ms": 500} if vad else None,
        condition_on_previous_text=False,
        temperature=0.0,
    )
    segs: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    for seg in segments:
        seg_words: list[dict[str, Any]] = []
        for w in (seg.words or []):
            text = (w.word or "").strip()
            if not text:
                continue
            item = {"start": round(float(w.start), 3), "end": round(float(w.end), 3), "word": text,
                    "probability": round(float(getattr(w, "probability", 0.0) or 0.0), 3)}
            seg_words.append(item)
            words.append({"start": item["start"], "end": item["end"], "word": item["word"]})
        segs.append({"start": round(float(seg.start), 3), "end": round(float(seg.end), 3),
                     "text": (seg.text or "").strip(), "words": seg_words})
    return words, segs, info


def _load_audio(audio_path: Path) -> Any:
    """Читает WAV в float32 mono 16 кГц сами (через ffmpeg), минуя декодер PyAV.

    В av 16+ убран аргумент metadata_errors, который использует faster-whisper 1.2.1
    при декодировании файлов, поэтому передаём модели готовый numpy-массив.
    """
    import numpy as np

    from . import media

    samples, sr = media.read_wav_16k(audio_path)
    arr = np.asarray(samples, dtype="float32")
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if int(sr) != 16000:
        raise RuntimeError(f"Ожидалось 16 кГц, получено {sr} Гц")
    return arr


def transcribe(audio_path: str | Path) -> dict[str, Any]:
    path = Path(audio_path)
    if active_engine() == "directml":
        audio = _load_audio(path)
        return whisper_onnx.transcribe_audio(audio, prefer="directml")
    model, backend = load_model()
    audio = _load_audio(path)
    try:
        words, segs, info = _run(model, audio, vad=True)
    except Exception as exc:  # noqa: BLE001
        if "onnx" in str(exc).lower() or "vad" in str(exc).lower():
            words, segs, info = _run(model, audio, vad=False)
        else:
            raise
    if not words:
        # тишина/музыка без речи: не считаем это ошибкой
        return {"words": [], "segments": [], "language": getattr(info, "language", None),
                "language_probability": None, "duration": getattr(info, "duration", None),
                "backend": backend}
    return {
        "words": words,
        "segments": segs,
        "language": getattr(info, "language", None),
        "language_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 3),
        "duration": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
        "backend": backend,
    }
