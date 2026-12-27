"""Нативное окно приложения: pywebview (Edge WebView2) вокруг существующего FastAPI-интерфейса.

Что происходит при запуске:
1. поднимаем uvicorn в фоновом потоке на 127.0.0.1 со случайным свободным портом;
2. открываем это же окно WebView2 без браузерной обвязки (вкладок, адресной строки);
3. отдаём JS несколько нативных действий: выбор видеофайла, открытие папки/файла экспорта,
   открытие внешних ссылок в системном браузере;
4. после закрытия окна гасим сервер. Незавершённые фоновые задачи при следующем запуске
   помечаются как прерванные (см. db.init_db()).

Логи пишутся в data/desktop.log (в pythonw без консоли туда же перенаправляются stdout/stderr).
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from . import config, db

WINDOW_TITLE = f"{config.APP_NAME} {config.APP_VERSION}"
_MUTEX_NAME = "Local\\ShortsCutterDesktop"
_ERROR_ALREADY_EXISTS = 183
_MUTEX_HANDLE: Any = None

log = logging.getLogger("shorts.desktop")


# ---------------------------------------------------------------------------
# Логи и одиночный экземпляр
# ---------------------------------------------------------------------------
def setup_logging(debug: bool = False) -> Path:
    """Настраивает логирование в data/desktop.log; возвращает путь к логу."""
    config.ensure_dirs()
    log_path = config.DATA_DIR / "desktop.log"
    handlers: list[logging.Handler] = []
    if sys.stdout is None or sys.stderr is None:
        # pythonw.exe / --windowed: консоли нет — print() и stderr уходят в тот же лог
        stream = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream
    else:
        handlers.append(logging.StreamHandler(sys.stderr))
    try:
        handlers.append(RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=2, encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    return log_path


def _message_box(text: str, title: str = WINDOW_TITLE, flags: int = 0x40) -> None:
    """Нативное окно сообщения Windows (0x40 — info, 0x10 — error)."""
    if os.name == "nt":
        try:
            ctypes.windll.user32.MessageBoxW(None, text, title, flags)
        except Exception:  # noqa: BLE001
            log.info("MessageBox: %s", text)
    else:
        log.info("MessageBox: %s", text)


def acquire_single_instance() -> Any | None:
    """Именованный мьютекс Windows. None — если приложение уже запущено."""
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.SetLastError(0)
        handle = kernel32.CreateMutexW(None, False, _MUTEX_NAME)
        if not handle:
            return True
        if kernel32.GetLastError() == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            return None
        return handle
    except Exception:  # noqa: BLE001
        return True


def _activate_existing_window() -> bool:
    """Пытается вывести на передний план окно уже запущенного приложения."""
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.FindWindowW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        user32.FindWindowW.restype = ctypes.c_void_p
        # окно первого экземпляра могло ещё не успеть создаться — даём ему пару секунд
        for _ in range(12):
            for title in (WINDOW_TITLE, config.APP_NAME, "Shorts Cutter — автонарезка и оценка виральности"):
                hwnd = user32.FindWindowW(None, title)
                if hwnd:
                    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                    user32.SetForegroundWindow(hwnd)
                    return True
            time.sleep(0.25)
    except Exception:  # noqa: BLE001
        pass
    return False


# ---------------------------------------------------------------------------
# Локальный сервер
# ---------------------------------------------------------------------------
def _bind_loopback() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    return sock, int(sock.getsockname()[1])


def _start_server(sock: socket.socket, port: int, debug: bool) -> tuple[Any, threading.Thread]:
    import uvicorn

    from .server import app

    uv_config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="debug" if debug else "info",
        access_log=debug,
        log_config=None,  # логирование уже настроено в setup_logging (корневой logger)
        lifespan="on",
    )
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(
        target=server.run,
        kwargs={"sockets": [sock]},
        name="shorts-uvicorn",
        daemon=True,
    )
    thread.start()
    return server, thread


def _wait_for_server(port: int, server: Any, thread: threading.Thread, timeout: float = 30.0) -> None:
    url = f"http://127.0.0.1:{port}/api/overview"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not thread.is_alive():
            raise RuntimeError("Локальный сервер завершился при запуске — подробности в data/desktop.log")
        if getattr(server, "started", False):
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
        time.sleep(0.1)
    raise RuntimeError("Локальный сервер не ответил за отведённое время — подробности в data/desktop.log")


# ---------------------------------------------------------------------------
# Нативные действия, доступные из JS: window.pywebview.api.*
# ---------------------------------------------------------------------------
class DesktopApi:
    """Мост JS → Python для настольного окна."""

    def __init__(self, base_url: str = "") -> None:
        # ВАЖНО: только приватные атрибуты. pywebview обходит все публичные атрибуты js_api
        # (dir + getattr) и рекурсивно превращает их в список методов — публичный self.window
        # приводил к обходу всего объекта Window и RecursionError при инъекции моста.
        self._window: Any = None
        self._base_url = base_url.rstrip("/")

    @staticmethod
    def _err(message: str) -> dict[str, Any]:
        log.warning("desktop api: %s", message)
        return {"ok": False, "error": message}

    def open_external(self, url: str) -> dict[str, Any]:
        """Открыть http(s)-ссылку в системном браузере (Shorts, YouTube и т.п.)."""
        url = str(url or "").strip()
        if not url.lower().startswith(("http://", "https://")):
            return self._err("Можно открыть только http(s)-ссылку")
        try:
            webbrowser.open(url)
            return {"ok": True}
        except Exception as exc:  # noqa: BLE001
            return self._err(f"Не удалось открыть ссылку: {exc}")

    def _export_path(self, candidate_id: Any) -> Path | None:
        try:
            cid = int(candidate_id)
        except (TypeError, ValueError):
            return None
        with db.db() as conn:
            row = conn.execute("SELECT export_path FROM candidates WHERE id=?", (cid,)).fetchone()
        if not row or not row["export_path"]:
            return None
        return (config.resolve_stored_path(row["export_path"]) / "short.mp4").resolve()

    def _export_folder(self, candidate_id: Any) -> Path | None:
        path = self._export_path(candidate_id)
        if path is None or not path.exists():
            return None
        return path.parent

    def open_export_file(self, candidate_id: Any) -> dict[str, Any]:
        """Открыть short.mp4 в программе по умолчанию (плеере)."""
        path = self._export_path(candidate_id)
        if path is None or not path.exists():
            return self._err("Экспортированный файл не найден — возможно, экспорт ещё не завершён.")
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                webbrowser.open(path.as_uri())
            return {"ok": True}
        except OSError as exc:
            return self._err(f"Не удалось открыть файл: {exc}")

    def open_export_folder(self, candidate_id: Any) -> dict[str, Any]:
        """Открыть папку экспорта клипа в Проводнике."""
        folder = self._export_folder(candidate_id)
        if folder is None:
            return self._err("Папка экспорта не найдена — возможно, экспорт ещё не завершён.")
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(folder))  # type: ignore[attr-defined]
            else:
                webbrowser.open(folder.as_uri())
            return {"ok": True}
        except OSError as exc:
            return self._err(f"Не удалось открыть папку: {exc}")

    def choose_video(self) -> dict[str, Any]:
        """Нативный диалог выбора видеофайла; возвращает {'path': '...'} или {'path': None}."""
        window = self._window
        if window is None:
            return self._err("Окно ещё не готово")
        try:
            import webview

            result = window.create_file_dialog(
                webview.OPEN_DIALOG,
                allow_multiple=False,
                file_types=("Видео (*.mp4;*.mov;*.mkv;*.webm;*.m4v;*.avi)", "Все файлы (*.*)"),
            )
        except Exception as exc:  # noqa: BLE001
            return self._err(f"Не удалось открыть диалог выбора файла: {exc}")
        if not result:
            return {"ok": True, "path": None}
        path = result[0] if isinstance(result, (list, tuple)) else str(result)
        return {"ok": True, "path": str(path)}

    def choose_save_path(self, default_name: Any = None) -> dict[str, Any]:
        """Нативный диалог сохранения ZIP-архива проекта; {'path': '...'} или {'path': None}."""
        window = self._window
        if window is None:
            return self._err("Окно ещё не готово")
        raw_name = os.path.basename(str(default_name or "").replace("\\", "/")).strip()
        name = raw_name or "shorts_project.zip"
        if not name.lower().endswith(".zip"):
            name += ".zip"
        try:
            config.PROJECT_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        try:
            import webview

            result = window.create_file_dialog(
                webview.SAVE_DIALOG,
                directory=str(config.PROJECT_DIR),
                save_filename=name,
                file_types=("Архив ZIP (*.zip)", "Все файлы (*.*)"),
            )
        except Exception as exc:  # noqa: BLE001
            return self._err(f"Не удалось открыть диалог сохранения: {exc}")
        if not result:
            return {"ok": True, "path": None}
        path = result[0] if isinstance(result, (list, tuple)) else str(result)
        path = str(path)
        if not path.lower().endswith(".zip"):
            path += ".zip"
        return {"ok": True, "path": path}


# ---------------------------------------------------------------------------
# Диагностический прогон (SHORTS_DESKTOP_SMOKE=1): проверить окно и закрыться
# ---------------------------------------------------------------------------
_SMOKE_JS = r"""
(function () {
  var vids = Array.prototype.slice.call(document.querySelectorAll('.phone video'));
  var api = (window.pywebview && window.pywebview.api) || null;
  return JSON.stringify({
    documentTitle: document.title,
    appTitle: (document.querySelector('h1') || {}).textContent || '',
    cards: document.querySelectorAll('.card').length,
    previews: vids.length,
    videoReady: vids.filter(function (v) { return v.readyState >= 1; }).length,
    inDesktop: document.documentElement.classList.contains('in-desktop'),
    pywebview: !!api,
    apiMethods: api ? Object.keys(api).sort() : [],
    desktopOnlyVisible: Array.prototype.slice.call(document.querySelectorAll('.desktop-only')).filter(function (el) {
      return el.offsetParent !== null;
    }).length,
    folderButtons: document.querySelectorAll('[data-action="open-folder"]').length
  });
})()
"""


def _smoke_worker(window: Any, api: DesktopApi) -> None:
    """Выполняется в отдельном потоке после старта GUI: ждёт загрузку UI, логирует факты, закрывает окно."""
    try:
        deadline = time.time() + 40
        result: dict[str, Any] | None = None
        while time.time() < deadline:
            try:
                raw = window.evaluate_js(_SMOKE_JS)
                if raw:
                    result = json.loads(raw) if isinstance(raw, str) else raw
                    if result.get("cards", 0) > 0 and result.get("pywebview"):
                        break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.4)
        log.info("SMOKE_RESULT %s", json.dumps(result, ensure_ascii=False))
        print("SMOKE_RESULT", json.dumps(result, ensure_ascii=False), flush=True)

        # Проверяем реальный вызов JS → Python (заведомо недопустимая схема, без побочных эффектов)
        try:
            window.evaluate_js(
                "(function () { window.__smokeApiResult = null;"
                " if (window.pywebview && window.pywebview.api) {"
                "   window.pywebview.api.open_external('file:///not-allowed').then(function (r) {"
                "     window.__smokeApiResult = r; });"
                " } return true; })()"
            )
            api_result = None
            api_deadline = time.time() + 8
            while time.time() < api_deadline:
                raw = window.evaluate_js("JSON.stringify(window.__smokeApiResult)")
                if raw and raw != "null":
                    api_result = json.loads(raw)
                    break
                time.sleep(0.15)
            log.info("SMOKE_API_RESULT %s", json.dumps(api_result, ensure_ascii=False))
            print("SMOKE_API_RESULT", json.dumps(api_result, ensure_ascii=False), flush=True)
        except Exception:  # noqa: BLE001
            log.exception("SMOKE_API_FAILED")
    except Exception:  # noqa: BLE001
        log.exception("SMOKE_FAILED")
    finally:
        try:
            window.destroy()
        except Exception:  # noqa: BLE001
            log.exception("SMOKE_DESTROY_FAILED")


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------
def _run_desktop(debug: bool = False) -> int:
    global _MUTEX_HANDLE
    handle = acquire_single_instance()
    if handle is None:
        if not _activate_existing_window():
            _message_box(
                "Shorts Cutter уже запущен.\n\nПереключитесь на уже открытое окно приложения.",
                WINDOW_TITLE,
                0x40,
            )
        return 0
    _MUTEX_HANDLE = handle

    try:
        import webview
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Не установлен pywebview. Выполните в папке проекта:\n"
            ".venv\\Scripts\\python.exe -m pip install pywebview"
        ) from exc

    sock, port = _bind_loopback()
    url = f"http://127.0.0.1:{port}/"
    server, thread = _start_server(sock, port, debug)
    try:
        _wait_for_server(port, server, thread)
        log.info("Сервер запущен: http://127.0.0.1:%d/ (данные: %s)", port, config.DATA_DIR)

        api = DesktopApi(base_url=url.rstrip("/"))
        window = webview.create_window(
            WINDOW_TITLE,
            url=url,
            js_api=api,
            width=1360,
            height=900,
            min_size=(1024, 700),
            background_color="#080c18",
            text_select=True,
            confirm_close=False,
        )
        api._window = window

        def _retitle() -> None:
            try:
                window.set_title(WINDOW_TITLE)
            except Exception:  # noqa: BLE001
                pass

        window.events.loaded += _retitle

        smoke = os.environ.get("SHORTS_DESKTOP_SMOKE") == "1"
        icon_path = config.STATIC_DIR / "icon.ico"
        start_kwargs: dict[str, Any] = {
            "gui": "edgechromium",
            "debug": debug,
            "func": _smoke_worker if smoke else None,
            "args": (window, api) if smoke else None,
        }
        if icon_path.is_file():
            start_kwargs["icon"] = str(icon_path)
        log.info("Открываю окно WebView2 (gui=edgechromium, debug=%s, smoke=%s)", debug, smoke)
        try:
            webview.start(**start_kwargs)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Не удалось запустить окно WebView2: {exc}\n\n"
                "Проверьте, что установлен компонент Microsoft Edge WebView2 Runtime "
                "(https://developer.microsoft.com/microsoft-edge/webview2/). "
                "Запасной вариант — запуск в браузере: run_web.bat."
            ) from exc
        log.info("Окно закрыто пользователем")
        return 0
    finally:
        server.should_exit = True
        thread.join(timeout=8)
        try:
            sock.close()
        except OSError:
            pass
        log.info("Настольное приложение остановлено")


def run_desktop(debug: bool = False) -> int:
    """Запускает нативное окно; при ошибке запуска показывает MessageBox и пишет лог."""
    log_path = setup_logging(debug)
    try:
        return _run_desktop(debug=debug)
    except Exception as exc:  # noqa: BLE001
        log.exception("Не удалось запустить настольное приложение")
        print(f"[desktop] ошибка запуска: {exc}", file=sys.stderr, flush=True)
        _message_box(
            f"Не удалось запустить настольное приложение Shorts Cutter.\n\n"
            f"{type(exc).__name__}: {exc}\n\n"
            f"Подробности: {log_path}\n\n"
            "Запасной вариант — запустить в браузере: run_web.bat",
            WINDOW_TITLE,
            0x10,
        )
        return 1
