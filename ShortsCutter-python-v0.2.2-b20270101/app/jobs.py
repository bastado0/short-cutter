"""Простая фоновая очередь задач (один воркер: GPU и рендер не любят параллельности)."""
from __future__ import annotations

import json
import queue
import threading
import traceback
from typing import Any, Callable

from . import config, db, deps, downloader, pipeline, ranker

_QUEUE: "queue.Queue[tuple[int, Callable[[Callable[..., None]], Any]]]" = queue.Queue()
_THREAD: threading.Thread | None = None
_LOCK = threading.Lock()


def start_worker() -> None:
    global _THREAD
    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return
        _THREAD = threading.Thread(target=_worker_loop, name="shorts-worker", daemon=True)
        _THREAD.start()


def submit(kind: str, ref_id: int | None, fn: Callable[[Callable[..., None]], Any]) -> int:
    start_worker()
    with db.db() as conn:
        cur = conn.execute(
            "INSERT INTO jobs(kind, ref_id, status, progress, created_at) VALUES(?,?,?,?,?)",
            (kind, ref_id, "queued", "в очереди", db.now()),
        )
        job_id = int(cur.lastrowid)
    _QUEUE.put((job_id, fn))
    return job_id


def _worker_loop() -> None:
    while True:
        job_id, fn = _QUEUE.get()
        try:
            with db.db() as conn:
                conn.execute("UPDATE jobs SET status='running', started_at=?, progress=? WHERE id=?",
                             (db.now(), "выполняется", job_id))

            def progress(message: str, percent: float | None = None) -> None:
                text = f"{int(round(percent))}% · {message}" if percent is not None else str(message)
                with db.db() as conn:
                    conn.execute("UPDATE jobs SET progress=? WHERE id=?", (text[:500], job_id))

            result = fn(progress)
            result_json = None
            if result is not None:
                try:
                    result_json = json.dumps(result, ensure_ascii=False, default=str)
                except Exception:
                    result_json = None
            with db.db() as conn:
                conn.execute("UPDATE jobs SET status='done', progress='готово', result=?, finished_at=? WHERE id=?",
                             (result_json, db.now(), job_id))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            with db.db() as conn:
                conn.execute("UPDATE jobs SET status='error', error=?, finished_at=? WHERE id=?",
                             (f"{type(exc).__name__}: {exc}"[:1500], db.now(), job_id))
        finally:
            _QUEUE.task_done()


def enqueue_analyze(source_id: int) -> int:
    return submit("analyze", source_id, lambda progress: pipeline.process_source(source_id, progress))


def enqueue_preview(candidate_id: int) -> int:
    with db.db() as conn:
        row = conn.execute("SELECT id FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        if not row:
            raise ValueError(f"Кандидат #{candidate_id} не найден")
        conn.execute("UPDATE candidates SET preview_pending=1 WHERE id=?", (candidate_id,))
    return submit("preview", candidate_id, lambda progress: pipeline.render_preview_job(candidate_id, progress))


def enqueue_export(candidate_id: int) -> int:
    return submit("export", candidate_id, lambda progress: pipeline.export_candidate(candidate_id, progress))


def enqueue_train() -> int:
    return submit("train", None, lambda progress: ranker.train_ranker())


def enqueue_deps(components: list[str]) -> int:
    """Фоновая установка/скачивание зависимостей (ffmpeg, модель Whisper, pip-пакет)."""
    ids = deps.normalize_components(components)
    return submit("deps", None, lambda progress: deps.install_dependencies(ids, progress))


def enqueue_download(url: str, clip_mode: str = "auto", clip_limit: Any = None) -> int:
    """Фоновое скачивание видео по ссылке (yt-dlp) с последующей регистрацией источника и анализом."""
    def _run(progress: Callable[..., None]) -> dict[str, Any]:
        from . import ytdlp_update
        # если фоновая проверка ещё не завершилась — быстро проверяем и при необходимости обновляем
        ytdlp_update.auto_update_if_available(progress)
        return downloader.download_and_add(url, clip_mode=clip_mode, clip_limit=clip_limit, progress=progress)

    return submit("download", None, _run)


def enqueue_ytdlp_update() -> int:
    """Ручное обновление yt-dlp из PyPI в data/engines/ytdlp."""
    from . import ytdlp_update
    return submit("ytdlp", None, lambda progress: ytdlp_update.update(progress))


def recent_jobs(limit: int = 12) -> list[dict[str, Any]]:
    with db.db() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def active_jobs() -> list[dict[str, Any]]:
    with db.db() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def wait_for_jobs(timeout: float | None = 600.0) -> bool:
    """Для CLI/тестов: дождаться выполнения всех задач очереди."""
    done = threading.Event()

    def waiter() -> None:
        _QUEUE.join()
        done.set()

    threading.Thread(target=waiter, daemon=True).start()
    return done.wait(timeout)
