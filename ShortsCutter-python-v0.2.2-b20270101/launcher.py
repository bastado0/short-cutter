"""Точка входа portable exe-сборки Shorts Cutter.

По умолчанию открывает нативное окно (pywebview + WebView2):
    ShortsCutter.exe
Запасной режим в браузере (как run_web.bat):
    ShortsCutter.exe --web [--port 8000] [--no-open]
Остальные команды CLI (analyze, synth, demo, fetch-model, train, list) пробрасываются как есть.
"""
from __future__ import annotations

import os
import sys
import traceback

_CLI_COMMANDS = {"desktop", "serve", "synth", "analyze", "demo", "fetch-model", "train", "list"}


def _dispatch(argv: list[str]) -> list[str]:
    if not argv:
        return ["desktop"]
    first = argv[0].strip().lower()
    if first in ("--web", "/web", "web", "--serve"):
        rest = list(argv[1:])
        args = ["serve"]
        if "--no-open" in rest:
            rest = [a for a in rest if a != "--no-open"]
        elif "--open" not in rest:
            args.append("--open")
        return args + rest
    if first in _CLI_COMMANDS:
        return list(argv)
    return list(argv)


def _fatal(exc: BaseException) -> None:
    """Показывает ошибку запуска, даже когда у windowed-exe нет консоли."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        from pathlib import Path
        base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
        log_dir = base / "data"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "startup_error.log").write_text(text, encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    if os.environ.get("SHORTS_HEADLESS") == "1":
        return
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None,
            f"Не удалось запустить Shorts Cutter.\n\n{type(exc).__name__}: {exc}\n\n"
            f"Подробности: data\\startup_error.log",
            "Shorts Cutter",
            0x10,
        )
    except Exception:  # noqa: BLE001
        pass


def _ensure_stdio(args: list[str]) -> None:
    """У windowed-exe нет консоли (sys.stdout/stderr = None); uvicorn и print требуют поток.

    Для команды desktop потоки сам перенаправляет desktop.setup_logging(),
    для остальных (serve и т.п.) направляем вывод в data/desktop.log.
    """
    if args and args[0] == "desktop":
        return
    if sys.stdout is not None and sys.stderr is not None:
        return
    stream = None
    try:
        from pathlib import Path
        base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
        log_dir = base / "data"
        log_dir.mkdir(parents=True, exist_ok=True)
        stream = open(log_dir / "desktop.log", "a", encoding="utf-8", buffering=1)
    except Exception:  # noqa: BLE001
        try:
            stream = open(os.devnull, "w", encoding="utf-8")
        except Exception:  # noqa: BLE001
            stream = None
    if stream is not None:
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream


def main() -> int:
    try:
        args = _dispatch(sys.argv[1:])
        _ensure_stdio(args)
        from app.cli import main as cli_main
        return int(cli_main(args) or 0)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        _fatal(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
