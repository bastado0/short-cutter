# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: portable «тонкий» Shorts Cutter (onedir).

Внутрь бандла попадает только фундамент (Python 3.12, FastAPI/uvicorn, pywebview,
OpenCV, scikit-learn/scipy, yt-dlp, numpy, встроенный pip, app/static).
Тяжёлые движки Whisper (faster-whisper + CUDA, onnxruntime-directml, onnxruntime),
ffmpeg и модели НЕ бандлятся — их ставит/скачивает окно зависимостей в data/ рядом с exe.
"""
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

project = os.path.abspath(SPECPATH)

datas = [("app/static", "app/static")]
binaries = []
hiddenimports = []

# встроенный pip (нужен для установки движков в data/engines/<engine> через --target)
hiddenimports += collect_submodules("pip")
datas += collect_data_files("pip")  # в т.ч. pip/_vendor/certifi/cacert.pem для HTTPS-загрузок
# yt-dlp (скачивание видео по ссылке)
hiddenimports += collect_submodules("yt_dlp")
# uvicorn (циклы/протоколы/lifespan подключаются по строкам)
hiddenimports += collect_submodules("uvicorn")
# pywebview + pythonnet/clr_loader (окно WebView2)
for pkg in ("webview", "clr_loader", "pythonnet"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
hiddenimports += [
    "webview.platforms.edgechromium", "webview.platforms.winforms",
    "multipart", "python_multipart", "email_validator",
]
datas += collect_data_files("certifi")
hiddenimports += ["certifi"]

excludes = [
    # движки Whisper и их бинарные зависимости — ставятся отдельно в data/engines/<engine>
    "faster_whisper", "ctranslate2", "onnxruntime", "nvidia", "av",
    "tokenizers", "huggingface_hub", "safetensors", "torch", "transformers",
    "onnx", "optimum",
    # лишние GUI/научные библиотеки
    "tkinter", "_tkinter", "matplotlib", "pandas", "PIL", "PyQt5", "PyQt6", "PySide6",
    "PySide2", "wx", "gi", "gtk", "IPython", "jupyter", "notebook", "pytest",
    "numba", "llvmlite", "soundfile", "librosa", "tensorflow", "keras",
]

a = Analysis(
    ["launcher.py"],
    pathex=[project],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
    # pip кладём на диск обычными .py (а не в PYZ): pip._vendor.distlib ищет свои ресурсы через FileFinder
    module_collection_mode={"pip": "py"},
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ShortsCutter",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=os.path.join(project, "app", "static", "icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ShortsCutter",
)
