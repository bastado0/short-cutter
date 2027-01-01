"""Тесты настольного моста DesktopApi (без запуска окна WebView2)."""
from __future__ import annotations

import ctypes
import os
import tempfile

# Изолированные данные, если файл запущен отдельно (при полном прогоне test_core уже задал каталог).
os.environ.setdefault("SHORTS_DATA_DIR", tempfile.mkdtemp(prefix="shorts_test_desktop_"))

import pytest  # noqa: E402

from app import config, db, desktop  # noqa: E402


# ---------------------------------------------------------------------------
# JS API: pywebview обходит публичные атрибуты js_api и падает на объектах вроде Window
# ---------------------------------------------------------------------------
def test_js_api_surface_is_safe_for_pywebview():
    api = desktop.DesktopApi(base_url="http://127.0.0.1:9/")
    public = sorted(name for name in dir(api) if not name.startswith("_"))
    assert public == ["choose_save_path", "choose_video", "open_export_file", "open_export_folder", "open_external"]
    for name in public:
        assert callable(getattr(api, name))
    # никаких публичных атрибутов-данных (окно, url и т.п.), которые pywebview начнёт обходить рекурсивно
    assert not [name for name in public if not callable(getattr(api, name))]


# ---------------------------------------------------------------------------
# open_external
# ---------------------------------------------------------------------------
def test_open_external_validates_scheme(monkeypatch):
    opened: list[str] = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda url, *a, **k: opened.append(url) or True)
    api = desktop.DesktopApi()
    for bad in ("", "file:///C:/Windows/win.ini", "javascript:alert(1)", "data:text/html,<b>x</b>", "not-a-url", "ftp://example.com"):
        res = api.open_external(bad)
        assert res["ok"] is False and res["error"], bad
    assert opened == []
    res = api.open_external("  https://www.youtube.com/shorts/abc  ")
    assert res == {"ok": True}
    assert opened == ["https://www.youtube.com/shorts/abc"]


# ---------------------------------------------------------------------------
# Открытие файла/папки экспорта
# ---------------------------------------------------------------------------
@pytest.fixture()
def exported_candidate(tmp_path):
    db.init_db()
    src_id, cid = 987650, 987650
    folder = config.DATA_DIR / "exports" / "c987650_test_export"
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "short.mp4"
    video.write_bytes(b"fake-mp4")
    with db.db() as conn:
        conn.execute("DELETE FROM candidates WHERE id=?", (cid,))
        conn.execute("DELETE FROM sources WHERE id=?", (src_id,))
        conn.execute(
            "INSERT INTO sources(id, filename, path, created_at) VALUES(?,?,?,?)",
            (src_id, "test.mp4", str(tmp_path / "test.mp4"), db.now()),
        )
        conn.execute(
            'INSERT INTO candidates(id, source_id, start, "end", duration, export_path, status, created_at, updated_at) '
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (cid, src_id, 0.0, 10.0, 10.0, f"exports/{folder.name}", "exported", db.now(), db.now()),
        )
    try:
        yield cid, folder, video
    finally:
        with db.db() as conn:
            conn.execute("DELETE FROM candidates WHERE id=?", (cid,))
            conn.execute("DELETE FROM sources WHERE id=?", (src_id,))
        for p in (video, folder):
            try:
                p.unlink() if p.is_file() else p.rmdir()
            except OSError:
                pass


def test_open_export_file_and_folder(exported_candidate, monkeypatch):
    cid, folder, video = exported_candidate
    started: list[str] = []
    monkeypatch.setattr(os, "startfile", lambda path, *a, **k: started.append(str(path)), raising=False)
    api = desktop.DesktopApi()

    assert api.open_export_file(cid) == {"ok": True}
    assert api.open_export_folder(cid) == {"ok": True}
    assert [os.path.normcase(os.path.abspath(p)) for p in started] == [
        os.path.normcase(str(video.resolve())),
        os.path.normcase(str(folder.resolve())),
    ]

    # чужие/несуществующие id и отсутствующий файл — аккуратная ошибка, без исключений
    started.clear()
    assert api.open_export_file(987651)["ok"] is False
    assert api.open_export_folder(987651)["ok"] is False
    assert api.open_export_file("nonsense")["ok"] is False
    assert api.open_export_folder(None)["ok"] is False
    assert started == []

    video.unlink()
    res_file = api.open_export_file(cid)
    res_folder = api.open_export_folder(cid)
    assert res_file["ok"] is False and res_file["error"]
    assert res_folder["ok"] is False and res_folder["error"]
    assert started == []


def test_open_export_file_and_folder_outside_data_dir(tmp_path, monkeypatch):
    db.init_db()
    src_id, cid = 987652, 987652
    folder = tmp_path / "custom_exports" / "c987652_custom"
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "short.mp4"
    video.write_bytes(b"fake-mp4")
    with db.db() as conn:
        conn.execute("DELETE FROM candidates WHERE id=?", (cid,))
        conn.execute("DELETE FROM sources WHERE id=?", (src_id,))
        conn.execute(
            "INSERT INTO sources(id, filename, path, created_at) VALUES(?,?,?,?)",
            (src_id, "test.mp4", str(tmp_path / "test.mp4"), db.now()),
        )
        conn.execute(
            'INSERT INTO candidates(id, source_id, start, "end", duration, export_path, status, created_at, updated_at) '
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (cid, src_id, 0.0, 10.0, 10.0, str(folder.resolve()), "exported", db.now(), db.now()),
        )
    started: list[str] = []
    monkeypatch.setattr(os, "startfile", lambda path, *a, **k: started.append(str(path)), raising=False)
    try:
        api = desktop.DesktopApi()
        assert api.open_export_file(cid) == {"ok": True}
        assert api.open_export_folder(cid) == {"ok": True}
        assert [os.path.normcase(os.path.abspath(p)) for p in started] == [
            os.path.normcase(str(video.resolve())),
            os.path.normcase(str(folder.resolve())),
        ]
    finally:
        with db.db() as conn:
            conn.execute("DELETE FROM candidates WHERE id=?", (cid,))
            conn.execute("DELETE FROM sources WHERE id=?", (src_id,))
        video.unlink(missing_ok=True)
        folder.rmdir()


# ---------------------------------------------------------------------------
# choose_video
# ---------------------------------------------------------------------------
def test_choose_video_requires_window_and_uses_open_dialog(monkeypatch):
    webview = pytest.importorskip("webview")
    from webview.util import parse_file_type

    api = desktop.DesktopApi()
    assert api.choose_video()["ok"] is False

    calls: list[dict] = []

    class FakeWindow:
        def __init__(self, result):
            self.result = result

        def create_file_dialog(self, dialog_type, **kwargs):
            calls.append({"dialog_type": dialog_type, **kwargs})
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    api._window = FakeWindow(("C:\\videos\\ролик.mp4",))
    res = api.choose_video()
    assert res == {"ok": True, "path": "C:\\videos\\ролик.mp4"}
    assert calls[-1]["dialog_type"] == webview.OPEN_DIALOG
    assert calls[-1]["allow_multiple"] is False
    for f in calls[-1]["file_types"]:
        parse_file_type(f)

    api._window = FakeWindow(None)
    assert api.choose_video() == {"ok": True, "path": None}

    api._window = FakeWindow(RuntimeError("диалог недоступен"))
    res = api.choose_video()
    assert res["ok"] is False and "диалог недоступен" in res["error"]


# ---------------------------------------------------------------------------
# choose_save_path
# ---------------------------------------------------------------------------
def test_choose_save_path_uses_save_dialog(monkeypatch):
    webview = pytest.importorskip("webview")
    from webview.util import parse_file_type

    api = desktop.DesktopApi()
    assert api.choose_save_path("shorts_project.zip")["ok"] is False

    calls: list[dict] = []

    class FakeWindow:
        def __init__(self, result):
            self.result = result

        def create_file_dialog(self, dialog_type, **kwargs):
            calls.append({"dialog_type": dialog_type, **kwargs})
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    api._window = FakeWindow(("C:\\backups\\project.zip",))
    res = api.choose_save_path("shorts_project_s1_20260101-120000.zip")
    assert res == {"ok": True, "path": "C:\\backups\\project.zip"}
    assert calls[-1]["dialog_type"] in (
        getattr(webview, "SAVE_DIALOG", None),
        getattr(getattr(webview, "FileDialog", None), "SAVE", None),
    )
    assert calls[-1]["save_filename"] == "shorts_project_s1_20260101-120000.zip"
    for f in calls[-1]["file_types"]:
        parse_file_type(f)

    # без расширения .zip — дописываем; без имени — подставляем имя по умолчанию
    api._window = FakeWindow(("C:\\backups\\my_project",))
    assert api.choose_save_path("")["path"] == "C:\\backups\\my_project.zip"
    assert calls[-1]["save_filename"] == "shorts_project.zip"

    api._window = FakeWindow(None)
    assert api.choose_save_path("x.zip") == {"ok": True, "path": None}

    api._window = FakeWindow(RuntimeError("диалог сохранения недоступен"))
    res = api.choose_save_path("x.zip")
    assert res["ok"] is False and "диалог сохранения недоступен" in res["error"]


# ---------------------------------------------------------------------------
# Одиночный экземпляр
# ---------------------------------------------------------------------------
@pytest.mark.skipif(os.name != "nt", reason="именованный мьютекс Windows")
def test_single_instance_mutex(monkeypatch):
    monkeypatch.setattr(desktop, "_MUTEX_NAME", f"Local\\ShortsCutterTest_{os.getpid()}")
    first = desktop.acquire_single_instance()
    assert first not in (None, True)
    try:
        assert desktop.acquire_single_instance() is None
    finally:
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(first))
    second = desktop.acquire_single_instance()
    assert second not in (None, True)
    ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(second))
