"""FastAPI-сервер + ручной ревью-интерфейс."""
from __future__ import annotations

import secrets
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db, deps, downloader, gpu, jobs, media, pipeline, ranker, settings, subtitles, ytdlp_update

JOB_KIND_LABELS = {"analyze": "анализ", "preview": "превью", "export": "экспорт", "train": "обучение ранкера",
                   "deps": "установка зависимостей", "download": "скачивание видео",
                   "ytdlp": "обновление yt-dlp"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    config.ensure_dirs()
    db.init_db()
    settings.load_settings()
    jobs.start_worker()
    ytdlp_update.start_background_check()
    yield


app = FastAPI(title=config.APP_NAME, version=config.APP_VERSION, lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)
config.ensure_dirs()
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
_TOKEN_COOKIE = "sc_token"
_TOKEN_HEADER = "x-session-token"
# Сессионный токен: генерируется при старте процесса и живёт только в памяти.
SESSION_TOKEN = secrets.token_urlsafe(32)
# Роуты без токена: только статика, главная (она и выдаёт cookie) и проверка живости.
_OPEN_PATHS = {"/", "/api/overview"}
_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'")


def _token_ok(request: Any) -> bool:
    tok = request.headers.get(_TOKEN_HEADER) or request.cookies.get(_TOKEN_COOKIE) or ""
    return bool(tok) and secrets.compare_digest(tok, SESSION_TOKEN)


def _host_only(host_header: str) -> str:
    """Имя хоста из заголовка Host (без порта; IPv6 в квадратных скобках)."""
    h = (host_header or "").strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end > 0 else h
    return h.split(":", 1)[0]


@app.middleware("http")
async def local_only_guard(request: Any, call_next: Any) -> Any:
    """Пускает только локальные запросы: защита от CSRF и DNS-rebinding.

    Host обязан быть loopback-адресом; если браузер прислал Origin — он должен совпадать
    с нашим Host; межсайтовые запросы (Sec-Fetch-Site: cross-site/same-site) отклоняются.
    """
    host_raw = (request.headers.get("host") or "").strip().lower()
    if _host_only(host_raw) not in _LOOPBACK_HOSTS:
        return JSONResponse({"detail": "Доступ запрещён: сервер принимает только локальные запросы."}, status_code=403)
    origin = request.headers.get("origin")
    if origin is not None:
        o = origin.strip().lower()
        parsed = urlsplit(o)
        if o == "null" or parsed.scheme not in ("http", "https") or parsed.netloc != host_raw:
            return JSONResponse({"detail": "Доступ запрещён: посторонний источник запроса."}, status_code=403)
    sfs = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sfs and sfs not in ("same-origin", "none"):
        return JSONResponse({"detail": "Доступ запрещён: межсайтовый запрос."}, status_code=403)
    path = request.url.path
    if (path.startswith("/api/") or path.startswith("/media/")) and path not in _OPEN_PATHS:
        if not _token_ok(request):
            return JSONResponse({"detail": "Доступ запрещён: нет сессионного токена. Откройте интерфейс заново."}, status_code=403)
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Content-Security-Policy", _CSP)
    return response


# ---------------------------------------------------------------------------
# Сериализация
# ---------------------------------------------------------------------------
def _media_url(candidate_id: int, kind: str, version: str | None = None) -> str | None:
    """URL медиафайла кандидата через контролируемый роут /media/{kind}/{id}."""
    rel = f"{kind}/c{int(candidate_id)}.mp4"
    if not (config.DATA_DIR / rel).exists():
        return None
    url = f"/media/{kind}/{int(candidate_id)}"
    if version:
        try:
            url += "?v=" + str(int(datetime.fromisoformat(version).timestamp()))
        except ValueError:
            pass
    return url


def _serialize_job(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["kind_label"] = JOB_KIND_LABELS.get(d["kind"], d["kind"])
    d["result"] = db.loads(d.get("result"), None)
    return d


def _serialize_source(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["candidates_count"] = d.get("candidates_count") or 0
    d["published_count"] = d.get("published_count") or 0
    mode = d.get("clip_mode") or "auto"
    d["clip_mode"] = mode if mode in pipeline.CLIP_MODES else "auto"
    try:
        d["clip_limit"] = int(d["clip_limit"]) if d.get("clip_limit") is not None else None
    except (TypeError, ValueError):
        d["clip_limit"] = None
    if d["clip_mode"] != "count":
        d["clip_limit"] = None
    try:
        d["source_size_bytes"] = Path(d["path"]).stat().st_size if d.get("path") else None
    except (OSError, ValueError):
        d["source_size_bytes"] = None
    return d


def _serialize_archive(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["archive_id"] = d.get("id")
    try:
        d["exists"] = bool(d.get("path")) and Path(d["path"]).is_file()
    except (OSError, ValueError):
        d["exists"] = False
    d["download_url"] = f"/api/projects/archives/{d['id']}/download"
    return d


def _serialize_candidate(row: Any, outcomes: dict[int, dict[str, Any]]) -> dict[str, Any]:
    d = dict(row)
    cid = int(d["id"])
    factors = db.loads(d.get("factors"), {}) or {}
    reasons = db.loads(d.get("reasons"), []) or []
    pub_fields = ("published_at", "url", "views", "avg_view_pct", "likes", "comments", "shares",
                  "subs_gained", "stats_updated_at")
    pub = {k: d.get(k) for k in pub_fields} if d.get("published_at") or d.get("stats_updated_at") else None
    updated = d.get("updated_at")
    export_rel = d.get("export_path")
    export_abs = str(config.resolve_stored_path(export_rel) / "short.mp4") if export_rel else None
    words = db.loads(d.get("words_json"), []) or []
    auto_cues = subtitles.auto_cues(words, d.get("duration"))
    custom_raw = db.loads(d.get("subtitles_json"), None)
    subtitles_custom = isinstance(custom_raw, list)
    subtitle_cues = custom_raw if subtitles_custom else auto_cues
    return {
        "id": cid,
        "source_id": d["source_id"],
        "source_filename": d.get("source_filename"),
        "start": d["start"],
        "end": d["end"],
        "duration": d["duration"],
        "text": d.get("text") or "",
        "title": d.get("title") or "",
        "hashtags": d.get("hashtags") or "",
        "description": d.get("description") or "",
        "score": d.get("score"),
        "heuristic_score": d.get("heuristic_score"),
        "ml_score": d.get("ml_score"),
        "llm_score": d.get("llm_score"),
        "factors": factors,
        "reasons": reasons,
        "status": d["status"],
        "notes": d.get("notes") or "",
        "preview_url": _media_url(cid, "previews", updated) if d.get("preview_path") else None,
        "preview_pending": bool(d.get("preview_pending")),
        "render_url": _media_url(cid, "renders", updated) if d.get("render_path") else None,
        "export_rel": export_rel,
        "export_abs": export_abs,
        "export_web": config.export_web_url(cid, export_rel),
        "subtitles": subtitle_cues,
        "subtitles_custom": subtitles_custom,
        "subtitles_count": len(subtitle_cues),
        "render_mode": d.get("render_mode"),
        "created_at": d.get("created_at"),
        "updated_at": updated,
        "publication": pub,
        "outcome": outcomes.get(cid),
    }


def overview() -> dict[str, Any]:
    with db.db() as conn:
        src_rows = conn.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM candidates c WHERE c.source_id=s.id) AS candidates_count, "
            "(SELECT COUNT(*) FROM candidates c WHERE c.source_id=s.id AND c.status='published') AS published_count "
            "FROM sources s ORDER BY s.id DESC"
        ).fetchall()
        cand_rows = conn.execute(
            "SELECT c.*, s.filename AS source_filename, s.path AS source_path, "
            "p.published_at, p.url, p.views, p.avg_view_pct, p.likes, p.comments, p.shares, p.subs_gained, p.stats_updated_at "
            "FROM candidates c JOIN sources s ON s.id=c.source_id "
            "LEFT JOIN publications p ON p.candidate_id=c.id "
            "ORDER BY COALESCE(c.score, 0) DESC, c.id ASC"
        ).fetchall()
        job_rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT 12").fetchall()
        archive_rows = conn.execute("SELECT * FROM project_archives ORDER BY id DESC").fetchall()
    outcomes = ranker.publication_outcomes()
    last_archives: dict[int, dict[str, Any]] = {}
    for r in archive_rows:
        sid = int(r["source_id"])
        if sid not in last_archives:
            last_archives[sid] = _serialize_archive(r)
    sources = []
    for r in src_rows:
        item = _serialize_source(r)
        item["last_archive"] = last_archives.get(int(item["id"]))
        sources.append(item)
    candidates = [_serialize_candidate(r, outcomes) for r in cand_rows]
    job_list = [_serialize_job(r) for r in job_rows]
    active = [j for j in job_list if j["status"] in ("queued", "running")]
    counts: dict[str, int] = {"sources": len(sources), "candidates": len(candidates)}
    for st in ("candidate", "approved", "rejected", "exported", "published"):
        counts[st] = sum(1 for c in candidates if c["status"] == st)
    return {
        "sources": sources,
        "candidates": candidates,
        "jobs": job_list,
        "active_jobs": active,
        "ranker": ranker.ranker_info(),
        "counts": counts,
        "config": {
            "app_name": config.APP_NAME,
            "app_version": config.APP_VERSION,
            "app_build": config.APP_BUILD,
            "app_version_string": config.version_string(),
            "llm_enabled": bool(config.LLM_API_KEY),
            "llm_model": config.LLM_MODEL if config.LLM_API_KEY else None,
            "whisper_model": config.WHISPER_MODEL,
            "whisper_device": config.WHISPER_DEVICE,
            "whisper_language": config.WHISPER_LANGUAGE,
            "gpu": gpu.detect(),
            "performance_mode": config.PERFORMANCE_MODE,
            "cpu_count": config.cpu_count(),
            "threads_background": config.performance_threads("background"),
            "threads_maximum": config.performance_threads("maximum"),
            "preview_top_n": config.PREVIEW_TOP_N,
            "max_candidates": config.MAX_CANDIDATES,
            "clip_limit_min": config.CLIP_LIMIT_MIN,
            "clip_limit_max": config.CLIP_LIMIT_MAX,
            "target": f"{config.TARGET_W}×{config.TARGET_H}",
            "preview": f"{config.PREVIEW_W}×{config.PREVIEW_H}",
            "clip_min": config.CLIP_MIN,
            "clip_max": config.CLIP_MAX,
            "clip_target": config.CLIP_TARGET,
            "export_dir": str(config.EXPORT_DIR),
            "data_dir": str(config.DATA_DIR),
        },
        "generated_at": db.now(),
    }


def _get_candidate(candidate_id: int) -> dict[str, Any]:
    with db.db() as conn:
        row = conn.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
    if not row:
        raise HTTPException(404, f"Кандидат #{candidate_id} не найден")
    return dict(row)


# ---------------------------------------------------------------------------
# Роуты
# ---------------------------------------------------------------------------
@app.get("/")
def index() -> FileResponse:
    """Главная страница; заодно выдаёт HttpOnly-cookie с сессионным токеном."""
    resp = FileResponse(str(config.STATIC_DIR / "index.html"), headers={"Cache-Control": "no-cache"})
    resp.set_cookie(_TOKEN_COOKIE, SESSION_TOKEN, httponly=True, samesite="strict", path="/")
    return resp


_MEDIA_KINDS = {"previews": "preview_path", "renders": "render_path"}


@app.get("/media/{kind}/{candidate_id}")
def media_file(kind: str, candidate_id: int) -> FileResponse:
    """Отдача превью/рендера/экспорта кандидата по ID, без доступа к остальным файлам data."""
    cand = _get_candidate(candidate_id)
    if kind == "exports":
        export_path = cand.get("export_path")
        if not export_path:
            raise HTTPException(404, "Экспорт для кандидата не найден.")
        path = (config.resolve_stored_path(export_path) / "short.mp4").resolve()
    elif kind in _MEDIA_KINDS:
        rel = cand.get(_MEDIA_KINDS[kind])
        if not rel:
            raise HTTPException(404, "Медиафайл кандидата не найден.")
        data_root = config.DATA_DIR.resolve()
        path = (data_root / rel).resolve()
        if not path.is_relative_to(data_root):
            raise HTTPException(404, "Медиафайл кандидата не найден.")
    else:
        raise HTTPException(404, "Неизвестный тип медиа.")
    if not path.is_file():
        raise HTTPException(404, "Файл ещё не готов.")
    return FileResponse(str(path), media_type="video/mp4")


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    return overview()


# ---------------------------------------------------------------------------
# Настройки (модель/устройство Whisper, папка экспорта, режим производительности)
# ---------------------------------------------------------------------------
@app.get("/api/settings")
def api_settings() -> dict[str, Any]:
    return settings.serialize_settings()


class SettingsIn(BaseModel):
    whisper_model: str | None = None
    whisper_device: str | None = None
    export_dir: str | None = None
    performance_mode: str | None = None


@app.put("/api/settings")
@app.post("/api/settings")
def api_settings_update(body: SettingsIn | None = Body(default=None)) -> dict[str, Any]:
    payload = body.model_dump() if body is not None else {}
    try:
        return settings.update_settings(payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


# ---------------------------------------------------------------------------
# Проверка и установка зависимостей (ffmpeg + Whisper)
# ---------------------------------------------------------------------------
@app.get("/api/ytdlp")
def api_ytdlp_status(remote: int = 0) -> dict[str, Any]:
    """Статус yt-dlp; remote=1 — дополнительно спросить PyPI (может занять до 6 с)."""
    st = ytdlp_update.status(remote=bool(remote))
    with db.db() as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE kind='ytdlp' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    st["last_job"] = _serialize_job(row) if row else None
    return st


@app.post("/api/ytdlp/update")
def api_ytdlp_update() -> dict[str, Any]:
    if any(j["kind"] in ("download", "ytdlp") for j in jobs.active_jobs()):
        raise HTTPException(409, "Скачивание или обновление yt-dlp уже выполняется — дождитесь завершения.")
    job_id = jobs.enqueue_ytdlp_update()
    return {"job_id": job_id}


@app.get("/api/deps")
def api_deps() -> dict[str, Any]:
    return deps.check_dependencies()


class DepsInstallIn(BaseModel):
    components: list[str] | None = None


@app.post("/api/deps/install")
def api_deps_install(body: DepsInstallIn = Body(...)) -> dict[str, Any]:
    if body is None:  # тело запроса обязательно (не даём ставить зависимости «пустым» POST)
        raise HTTPException(400, "Нужно передать тело запроса: {\"components\": [...]}.")
    try:
        requested = deps.normalize_components(body.components)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    status = deps.check_dependencies()
    missing = [c["id"] for c in status["components"] if not c["ok"]]
    if not missing:
        raise HTTPException(409, "Все зависимости уже установлены.")
    selected = [cid for cid in (requested or missing) if cid in missing]
    if not selected:
        raise HTTPException(409, "Выбранные компоненты уже установлены.")
    by_id = {c["id"]: c for c in status["components"]}
    not_installable = [cid for cid in selected if not by_id[cid].get("installable")]
    if not_installable:
        hints = "; ".join(filter(None, (by_id[cid].get("manual") for cid in not_installable)))
        raise HTTPException(400, "Автоматическая установка недоступна" + (f": {hints}" if hints else "."))
    if any(j["kind"] == "deps" for j in jobs.active_jobs()):
        raise HTTPException(409, "Установка зависимостей уже выполняется.")
    job_id = jobs.enqueue_deps(selected)
    return {"job_id": job_id, "components": selected}


class SourcePathIn(BaseModel):
    path: str
    clip_mode: str = "auto"
    clip_limit: int | None = None


@app.post("/api/sources/url")
def api_add_source_url(body: SourcePathIn) -> dict[str, Any]:
    """Скачивает видео по ссылке (drag & drop ссылки / вставка в поле пути) и ставит анализ в очередь."""
    url = downloader.extract_url(body.path)
    if not url:
        raise HTTPException(400, "Укажите корректную ссылку на видео (http:// или https://).")
    try:
        clip_mode, clip_limit = pipeline.normalize_clip_options(body.clip_mode, body.clip_limit)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if any(j["kind"] == "download" for j in jobs.active_jobs()):
        raise HTTPException(409, "Скачивание видео уже выполняется — дождитесь завершения.")
    job_id = jobs.enqueue_download(url, clip_mode=clip_mode, clip_limit=clip_limit)
    return {"job_id": job_id, "url": url, "clip_mode": clip_mode, "clip_limit": clip_limit}


def _validate_source_path(raw: str) -> Path:
    """Локальный путь для импорта: только существующий файл с видео-расширением.

    Служебные области data/ (база, движки, модели, экспорт) и папка кода закрыты.
    """
    try:
        path = Path(str(raw or "").strip().strip('"')).expanduser().resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(400, "Некорректный путь к файлу.") from exc
    if path.suffix.lower() not in _VIDEO_EXTS:
        raise HTTPException(400, "Можно добавить только видеофайл: " + ", ".join(sorted(_VIDEO_EXTS)) + ".")
    if not path.is_file():
        raise HTTPException(404, f"Файл не найден: {path}")
    data_root = config.DATA_DIR.resolve()
    if path.is_relative_to(data_root):
        allowed = (config.INBOX_DIR, config.WORK_DIR, config.PROJECT_DIR, config.SYNTH_DIR)
        if not any(path.is_relative_to(d.resolve()) for d in allowed):
            raise HTTPException(400, "Файлы из служебных папок data/ добавлять нельзя.")
    if path.is_relative_to(config.STATIC_DIR.resolve()):
        raise HTTPException(400, "Этот путь недоступен для импорта.")
    return path


@app.post("/api/sources/add")
def api_add_source(body: SourcePathIn) -> dict[str, Any]:
    path = _validate_source_path(body.path)
    try:
        clip_mode, clip_limit = pipeline.normalize_clip_options(body.clip_mode, body.clip_limit)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    try:
        source_id = pipeline.add_source(path, clip_mode=clip_mode, clip_limit=clip_limit)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Не удалось добавить видео: {exc}")
    job_id = jobs.enqueue_analyze(source_id)
    return {"source_id": source_id, "job_id": job_id, "clip_mode": clip_mode, "clip_limit": clip_limit}


@app.post("/api/sources/upload")
def api_upload_source(
    file: UploadFile = File(...),
    clip_mode: str = Form("auto"),
    clip_limit: str | None = Form(None),
) -> dict[str, Any]:
    try:
        clip_mode, limit = pipeline.normalize_clip_options(clip_mode, clip_limit)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    original = media.safe_filename(file.filename or "video.mp4")
    ext = Path(original).suffix.lower()
    if ext not in _VIDEO_EXTS:
        file.file.close()
        raise HTTPException(400, "Допустимы только видеофайлы: " + ", ".join(sorted(_VIDEO_EXTS)))
    config.INBOX_DIR.mkdir(parents=True, exist_ok=True)
    # на диск кладём под своим безопасным именем; исходное имя остаётся только для отображения
    dest = config.INBOX_DIR / f"upload_{uuid.uuid4().hex[:12]}{ext}"
    size = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > config.MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        413, f"Файл больше допустимого размера ({config.MAX_UPLOAD_BYTES // (1024 * 1024)} МБ)."
                    )
                out.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    finally:
        file.file.close()
    if dest.stat().st_size < 1024:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "Файл пустой или слишком маленький.")
    try:
        source_id = pipeline.add_source(dest, filename=original, clip_mode=clip_mode, clip_limit=limit)
    except ValueError as exc:
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(409, str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Не удалось прочитать видео: {exc}")
    job_id = jobs.enqueue_analyze(source_id)
    return {"source_id": source_id, "job_id": job_id, "clip_mode": clip_mode, "clip_limit": limit}


@app.post("/api/sources/{source_id}/reanalyze")
def api_reanalyze_source(source_id: int) -> dict[str, Any]:
    with db.db() as conn:
        row = conn.execute("SELECT id, status FROM sources WHERE id=?", (source_id,)).fetchone()
    if not row:
        raise HTTPException(404, f"Источник #{source_id} не найден")
    with db.db() as conn:
        published = conn.execute(
            "SELECT COUNT(*) AS n FROM publications p JOIN candidates c ON c.id=p.candidate_id WHERE c.source_id=?",
            (source_id,),
        ).fetchone()["n"]
    if published:
        raise HTTPException(409, "У источника уже есть опубликованные клипы — повторный анализ отключён.")
    if any(j["kind"] == "analyze" and j["ref_id"] == source_id for j in jobs.active_jobs()):
        raise HTTPException(409, "Анализ этого источника уже идёт.")
    job_id = jobs.enqueue_analyze(source_id)
    return {"source_id": source_id, "job_id": job_id}


class SaveProjectIn(BaseModel):
    dest: str | None = None
    include_source: bool = False


@app.post("/api/sources/{source_id}/save")
def api_save_project(source_id: int, body: SaveProjectIn | None = Body(default=None)) -> dict[str, Any]:
    body = body or SaveProjectIn()
    dest = (body.dest or "").strip() or None
    try:
        return pipeline.save_project(source_id, dest=dest, include_source=bool(body.include_source))
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except OSError as exc:
        raise HTTPException(400, f"Не удалось сохранить архив проекта: {exc}")


@app.get("/api/projects/archives/{archive_id}/download")
def api_download_archive(archive_id: int) -> FileResponse:
    with db.db() as conn:
        row = conn.execute("SELECT filename, path FROM project_archives WHERE id=?", (archive_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Архив проекта не найден")
    path = Path(row["path"])
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    if not (resolved.is_relative_to(config.PROJECT_DIR.resolve()) or resolved.is_relative_to(config.DATA_DIR.resolve())):
        raise HTTPException(404, "Файл архива не найден на диске — возможно, он перемещён или удалён.")
    if not resolved.is_file():
        raise HTTPException(404, "Файл архива не найден на диске — возможно, он перемещён или удалён.")
    return FileResponse(str(resolved), media_type="application/zip", filename=row["filename"])


@app.delete("/api/sources/{source_id}")
def api_delete_source(source_id: int) -> dict[str, Any]:
    try:
        return pipeline.delete_source(source_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


class CandidatePatch(BaseModel):
    status: str | None = None
    title: str | None = None
    notes: str | None = None


@app.patch("/api/candidates/{candidate_id}")
def api_patch_candidate(candidate_id: int, body: CandidatePatch) -> dict[str, Any]:
    try:
        return pipeline.set_candidate(candidate_id, new_status=body.status, title=body.title, notes=body.notes)
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


class SubtitlesIn(BaseModel):
    cues: list[dict[str, Any]] | None = None
    reset: bool = False


@app.get("/api/candidates/{candidate_id}/subtitles")
def api_get_subtitles(candidate_id: int) -> dict[str, Any]:
    try:
        return pipeline.get_candidate_subtitles(candidate_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@app.put("/api/candidates/{candidate_id}/subtitles")
def api_set_subtitles(candidate_id: int, body: SubtitlesIn | None = Body(default=None)) -> dict[str, Any]:
    cand = _get_candidate(candidate_id)
    try:
        result = pipeline.set_candidate_subtitles(
            candidate_id,
            cues=body.cues if body is not None else None,
            reset=bool(body.reset) if body is not None else False,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    # Сразу обновляем превью, чтобы правки субтитров были видны в карточке.
    try:
        result["preview_job_id"] = jobs.enqueue_preview(candidate_id)
    except Exception:  # noqa: BLE001
        result["preview_job_id"] = None
    # Для уже экспортированного клипа автоматически перерисовываем и готовый файл.
    if cand.get("status") == "exported":
        try:
            result["export_job_id"] = jobs.enqueue_export(candidate_id)
        except Exception:  # noqa: BLE001
            result["export_job_id"] = None
    return result


@app.get("/api/candidates/{candidate_id}/export")
def api_export_file(candidate_id: int) -> FileResponse:
    cand = _get_candidate(candidate_id)
    if not cand.get("export_path"):
        raise HTTPException(404, "Клип ещё не экспортирован.")
    path = config.resolve_stored_path(cand["export_path"]) / "short.mp4"
    if not path.is_file():
        raise HTTPException(404, "Файл экспорта не найден на диске — возможно, он перемещён или удалён.")
    return FileResponse(str(path), media_type="video/mp4")


@app.post("/api/candidates/{candidate_id}/preview")
def api_preview(candidate_id: int) -> dict[str, Any]:
    cand = _get_candidate(candidate_id)
    if cand.get("preview_pending"):
        raise HTTPException(409, "Превью уже готовится.")
    job_id = jobs.enqueue_preview(candidate_id)
    return {"job_id": job_id}


@app.post("/api/candidates/{candidate_id}/export")
def api_export(candidate_id: int) -> dict[str, Any]:
    cand = _get_candidate(candidate_id)
    if cand["status"] not in ("approved", "exported"):
        raise HTTPException(409, "Сначала одобрите клип (кнопка «Одобрить»).")
    job_id = jobs.enqueue_export(candidate_id)
    return {"job_id": job_id}


class PublishIn(BaseModel):
    published_at: str | None = None
    url: str | None = None


@app.post("/api/candidates/{candidate_id}/publish")
def api_publish(candidate_id: int, body: PublishIn) -> dict[str, Any]:
    try:
        return pipeline.mark_published(candidate_id, body.published_at, body.url)
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.put("/api/candidates/{candidate_id}/stats")
def api_stats(candidate_id: int, payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    try:
        return pipeline.save_stats(candidate_id, payload or {})
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/ranker/train")
def api_train_ranker() -> dict[str, Any]:
    info = ranker.ranker_info()
    if info["n_labeled"] < info["min_required"]:
        raise HTTPException(
            409,
            f"Для обучения нужно минимум {info['min_required']} опубликованных клипов со статистикой "
            f"(сейчас {info['n_labeled']}).",
        )
    if any(j["kind"] == "train" for j in jobs.active_jobs()):
        raise HTTPException(409, "Обучение уже идёт.")
    return {"job_id": jobs.enqueue_train()}
