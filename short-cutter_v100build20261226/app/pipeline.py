"""Основной конвейер: анализ источника, превью, экспорт, публикация, статистика."""
from __future__ import annotations

import json
import shutil
import traceback
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import candidates as C
from . import config, db, features as F, media, ranker, render, scoring, subtitles, transcribe

ProgressCb = Callable[..., None]

EDITABLE_STATUSES = ("candidate", "approved", "rejected", "exported", "published")
CLIP_MODES = ("auto", "count", "full")


def normalize_clip_options(clip_mode: Any = None, clip_limit: Any = None) -> tuple[str, int | None]:
    """Проверяет режим нарезки: auto (лучшие клипы), count (N клипов), full (всё видео).

    Возвращает (mode, limit); limit задан только для count.
    """
    mode = str(clip_mode or "auto").strip().lower()
    if mode not in CLIP_MODES:
        raise ValueError("Неизвестный режим нарезки. Доступно: auto — лучшие клипы, count — заданное количество, full — всё видео.")
    if mode != "count":
        return mode, None
    if clip_limit is None or (isinstance(clip_limit, str) and not clip_limit.strip()):
        raise ValueError("Для режима «заданное количество клипов» укажите число клипов.")
    try:
        limit = int(str(clip_limit).strip())
    except (TypeError, ValueError):
        raise ValueError("Количество клипов должно быть целым числом.")
    if limit < config.CLIP_LIMIT_MIN or limit > config.CLIP_LIMIT_MAX:
        raise ValueError(
            f"Количество клипов должно быть от {config.CLIP_LIMIT_MIN} до {config.CLIP_LIMIT_MAX}."
        )
    return mode, limit


def _noop(message: str, percent: float | None = None) -> None:  # pragma: no cover
    pass


def _upd_source(source_id: int, **fields: Any) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    with db.db() as conn:
        conn.execute(f"UPDATE sources SET {cols} WHERE id=?", list(fields.values()) + [source_id])


def _upd_candidate(candidate_id: int, **fields: Any) -> None:
    if not fields:
        return
    fields.setdefault("updated_at", db.now())
    cols = ", ".join(f"{k}=?" for k in fields)
    with db.db() as conn:
        conn.execute(f"UPDATE candidates SET {cols} WHERE id=?", list(fields.values()) + [candidate_id])


def make_progress(progress: ProgressCb | None) -> Callable[[str, float | None], None]:
    if progress is None:
        return _noop

    def cb(message: str, percent: float | None = None) -> None:
        try:
            progress(message, percent)
        except TypeError:
            progress(message)  # type: ignore[call-arg]

    return cb


# ---------------------------------------------------------------------------
# Источники
# ---------------------------------------------------------------------------
def add_source(video_path: str | Path, filename: str | None = None,
               allow_duplicate: bool = False, clip_mode: str = "auto",
               clip_limit: Any = None) -> int:
    config.ensure_dirs()
    clip_mode, clip_limit = normalize_clip_options(clip_mode, clip_limit)
    path = Path(video_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    sha = media.sha256_file(path)
    with db.db() as conn:
        if not allow_duplicate:
            existing = conn.execute("SELECT id, filename FROM sources WHERE sha256=? ORDER BY id LIMIT 1", (sha,)).fetchone()
            if existing:
                raise ValueError(f"Это видео уже добавлено как источник #{existing['id']} ({existing['filename']}).")
        info = media.probe(path)
        cur = conn.execute(
            "INSERT INTO sources(filename, path, sha256, duration, width, height, fps, clip_mode, clip_limit, "
            "status, progress, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (filename or path.name, str(path), sha, info["duration"], info["width"], info["height"],
             info["fps"], clip_mode, clip_limit, "queued", "в очереди", db.now()),
        )
        return int(cur.lastrowid)


def register_upload(saved_path: str | Path, filename: str, clip_mode: str = "auto",
                    clip_limit: Any = None) -> int:
    return add_source(saved_path, filename=filename, allow_duplicate=False,
                      clip_mode=clip_mode, clip_limit=clip_limit)


def set_clip_options(source_id: int, clip_mode: str = "auto", clip_limit: Any = None) -> dict[str, Any]:
    """Меняет режим нарезки у существующего источника (например, перед повторным анализом из CLI)."""
    mode, limit = normalize_clip_options(clip_mode, clip_limit)
    with db.db() as conn:
        cur = conn.execute("UPDATE sources SET clip_mode=?, clip_limit=? WHERE id=?", (mode, limit, source_id))
        if cur.rowcount == 0:
            raise ValueError(f"Источник #{source_id} не найден")
    return {"source_id": source_id, "clip_mode": mode, "clip_limit": limit}


def _load_audio_samples(audio_path: Path) -> tuple[Any, int]:
    try:
        from .media import read_wav_16k
        samples, sr = read_wav_16k(audio_path)
        return samples, sr
    except Exception:
        return None, 0


def process_source(source_id: int, progress: ProgressCb | None = None) -> dict[str, Any]:
    """Полный анализ источника: аудио → транскрипт → кандидаты → скор → превью."""
    report = make_progress(progress)
    with db.db() as conn:
        src = conn.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
    if not src:
        raise ValueError(f"Источник #{source_id} не найден")
    source = dict(src)
    clip_mode, clip_limit = normalize_clip_options(source.get("clip_mode") or "auto", source.get("clip_limit"))
    src_path = Path(source["path"])
    try:
        _upd_source(source_id, status="processing", error=None, progress="подготовка")
        report("проверяю видео", 2)
        info = media.probe(src_path)
        _upd_source(source_id, duration=info["duration"], width=info["width"], height=info["height"], fps=info["fps"])
        work = config.WORK_DIR / f"source_{source_id}"
        work.mkdir(parents=True, exist_ok=True)

        audio_path: Path | None = None
        samples, sr = None, 0
        transcript: dict[str, Any] = {"words": [], "segments": []}
        if info.get("has_audio"):
            report("извлекаю аудио", 5)
            try:
                audio_path = media.extract_audio(src_path, work / "audio.wav")
                samples, sr = _load_audio_samples(audio_path)
            except Exception as exc:  # noqa: BLE001
                print(f"[pipeline] аудио не извлечено: {exc}")
                audio_path = None
        if audio_path is not None:
            report(f"транскрибирую (Whisper {config.WHISPER_MODEL})", 10)
            transcript = transcribe.transcribe(audio_path)
            (work / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False, indent=1), encoding="utf-8")
        words = transcript.get("words") or []
        _upd_source(source_id, language=transcript.get("language"))

        report("нарезаю кандидатов", 55)
        if clip_mode == "full":
            candidates_raw = C.build_coverage_candidates(words, float(info["duration"]))
        else:
            candidates_raw = C.build_candidates(words, float(info["duration"]))
        if not candidates_raw:
            raise RuntimeError("Не удалось получить ни одного фрагмента (слишком короткое видео).")

        total = max(1, len(candidates_raw))
        scored: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates_raw):
            report(f"оцениваю фрагменты {idx + 1}/{total}", 55 + 25 * idx / total)
            astats = F.audio_stats(samples, sr, cand["start"], cand["end"]) if samples is not None else None
            res = scoring.full_score(cand["text"], cand["words"], cand["duration"], astats,
                                     use_llm=bool(config.LLM_API_KEY))
            title = F.make_title(cand["text"]) if cand["text"] else f"Фрагмент {idx + 1}"
            hashtags = F.make_hashtags(cand["text"])
            scored.append({
                **cand,
                "title": title,
                "hashtags": hashtags,
                "description": F.make_description(cand["text"], hashtags) if cand["text"] else "",
                **res,
            })

        if clip_mode == "full":
            selected = list(scored)  # последовательные окна уже покрывают всё видео без наложений
        else:
            max_n = clip_limit if clip_mode == "count" and clip_limit else config.MAX_CANDIDATES
            selected = C.nms(scored, max_n=max_n)
        selected.sort(key=lambda c: -(c.get("score") or 0.0))

        with db.db() as conn:
            published = conn.execute(
                "SELECT COUNT(*) AS n FROM publications p JOIN candidates c ON c.id=p.candidate_id WHERE c.source_id=?",
                (source_id,),
            ).fetchone()["n"]
            if published:
                raise RuntimeError("У источника уже есть опубликованные клипы — повторный анализ отключён.")
            conn.execute("DELETE FROM candidates WHERE source_id=?", (source_id,))
            now = db.now()
            ids: list[int] = []
            for c in selected:
                cur = conn.execute(
                    'INSERT INTO candidates(source_id, start, "end", duration, text, title, hashtags, description, '
                    "score, heuristic_score, ml_score, llm_score, factors, reasons, features, words_json, status, "
                    "created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (source_id, c["start"], c["end"], c["duration"], c["text"], c["title"], c["hashtags"],
                     c["description"], c["score"], c["heuristic_score"], c["ml_score"], c["llm_score"],
                     json.dumps(c["factors"], ensure_ascii=False), json.dumps(c["reasons"], ensure_ascii=False),
                     json.dumps(c["features"], ensure_ascii=False), json.dumps(c["words"], ensure_ascii=False),
                     "candidate", now, now),
                )
                ids.append(int(cur.lastrowid))

        # превью для топ-N (ошибка превью не валит анализ)
        top_n = ids[: max(0, config.PREVIEW_TOP_N)]
        for i, cid in enumerate(top_n):
            report(f"рендерю превью {i + 1}/{len(top_n)}", 80 + 18 * i / max(1, len(top_n)))
            try:
                generate_preview(cid)
            except Exception as exc:  # noqa: BLE001
                print(f"[pipeline] превью #{cid} не удалось: {exc}")
                _upd_candidate(cid, preview_pending=0)

        backend = transcript.get("backend") or {}
        backend_str = "/".join(str(backend.get(k)) for k in ("device", "compute_type", "model") if backend.get(k)) or None
        _upd_source(source_id, status="ready", progress="готово", analyzed_at=db.now(),
                    backend=backend_str, error=None)
        report("анализ завершён", 100)
        return {"source_id": source_id, "candidates": len(ids), "previews": len(top_n),
                "clip_mode": clip_mode, "clip_limit": clip_limit,
                "language": transcript.get("language"), "backend": backend_str}
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        print("[pipeline] ошибка анализа:\n" + traceback.format_exc())
        _upd_source(source_id, status="error", error=msg[:1500], progress=None)
        raise


# ---------------------------------------------------------------------------
# Превью и экспорт
# ---------------------------------------------------------------------------
def _candidate_with_source(candidate_id: int) -> tuple[dict[str, Any], dict[str, Any]]:
    with db.db() as conn:
        row = conn.execute(
            "SELECT c.*, s.path AS source_path, s.filename AS source_filename, s.status AS source_status "
            "FROM candidates c JOIN sources s ON s.id=c.source_id WHERE c.id=?", (candidate_id,)
        ).fetchone()
    if not row:
        raise ValueError(f"Кандидат #{candidate_id} не найден")
    d = dict(row)
    source = {"id": d["source_id"], "path": d["source_path"], "filename": d["source_filename"]}
    return d, source


def _custom_cues(candidate: dict[str, Any]) -> list[dict[str, Any]] | None:
    raw = db.loads(candidate.get("subtitles_json"), None)
    return raw if isinstance(raw, list) else None


def _subtitle_payload(row: Any) -> dict[str, Any]:
    d = dict(row)
    words = db.loads(d.get("words_json"), []) or []
    duration = float(d.get("duration") or 0.0)
    auto = subtitles.auto_cues(words, duration)
    custom_raw = db.loads(d.get("subtitles_json"), None)
    custom = isinstance(custom_raw, list)
    cues = custom_raw if custom else auto
    return {
        "candidate_id": int(d["id"]),
        "duration": duration,
        "title": d.get("title") or "",
        "cues": cues,
        "auto_cues": auto,
        "custom": custom,
    }


def get_candidate_subtitles(candidate_id: int) -> dict[str, Any]:
    """Текущие субтитры клипа: ручные (если сохранены) или автоматические из слов Whisper."""
    with db.db() as conn:
        row = conn.execute(
            "SELECT id, duration, title, words_json, subtitles_json FROM candidates WHERE id=?",
            (candidate_id,),
        ).fetchone()
    if not row:
        raise ValueError(f"Кандидат #{candidate_id} не найден")
    return _subtitle_payload(row)


def set_candidate_subtitles(candidate_id: int, cues: Any = None, reset: bool = False) -> dict[str, Any]:
    """Сохраняет отредактированные субтитры клипа или сбрасывает их к автоматическим.

    Возвращает актуальные субтитры (см. get_candidate_subtitles).
    """
    with db.db() as conn:
        row = conn.execute(
            "SELECT id, duration, status, subtitles_json FROM candidates WHERE id=?",
            (candidate_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Кандидат #{candidate_id} не найден")
        active = conn.execute(
            "SELECT 1 FROM jobs WHERE kind IN ('preview','export') AND ref_id=? "
            "AND status IN ('queued','running') LIMIT 1",
            (candidate_id,),
        ).fetchone()
        if active:
            raise RuntimeError("Клип уже рендерится — дождитесь окончания превью или экспорта.")
        if reset:
            value: str | None = None
        else:
            if cues is None:
                raise ValueError("Передайте список фраз субтитров или reset=true.")
            normalized = subtitles.normalize_cues(cues, float(row["duration"] or 0.0))
            value = json.dumps(normalized, ensure_ascii=False)
        conn.execute(
            "UPDATE candidates SET subtitles_json=?, updated_at=? WHERE id=?",
            (value, db.now(), candidate_id),
        )
    return get_candidate_subtitles(candidate_id)


def generate_preview(candidate_id: int, progress: ProgressCb | None = None) -> Path:
    candidate, source = _candidate_with_source(candidate_id)
    report = make_progress(progress)
    words = db.loads(candidate["words_json"], [])
    cues = _custom_cues(candidate)
    out = config.PREVIEW_DIR / f"c{candidate_id}.mp4"
    _upd_candidate(candidate_id, preview_pending=1)

    def render_cb(pct: float, msg: str) -> None:
        report(f"превью #{candidate_id}: {msg}", pct)

    try:
        render_kwargs: dict[str, Any] = {
            "words": words, "title": candidate["title"] or "", "subs": True, "mode": "auto",
            "crf": 25, "preset": "veryfast", "progress_cb": render_cb,
        }
        if cues is not None:
            render_kwargs["cues"] = cues
        render.render_clip(
            source["path"], candidate["start"], candidate["end"], out,
            config.PREVIEW_W, config.PREVIEW_H, **render_kwargs,
        )
        _upd_candidate(candidate_id, preview_path=f"previews/c{candidate_id}.mp4", preview_pending=0)
        return out
    except Exception:
        _upd_candidate(candidate_id, preview_pending=0)
        raise


def export_candidate(candidate_id: int, progress: ProgressCb | None = None) -> dict[str, Any]:
    report = make_progress(progress)
    candidate, source = _candidate_with_source(candidate_id)
    status = candidate["status"]
    if status not in ("approved", "exported"):
        raise RuntimeError(f"Экспорт возможен только для одобренных клипов (статус: {status}).")
    words = db.loads(candidate["words_json"], [])
    cues = _custom_cues(candidate)
    out_render = config.RENDER_DIR / f"c{candidate_id}.mp4"
    report("рендерю финальный клип 1080×1920", 2)

    def render_cb(pct: float, msg: str) -> None:
        report(f"{msg}", min(85.0, 2.0 + pct * 0.83))

    render_kwargs: dict[str, Any] = {
        "words": words, "title": candidate["title"] or "", "subs": True, "mode": "auto",
        "crf": 20, "preset": "veryfast", "progress_cb": render_cb,
    }
    if cues is not None:
        render_kwargs["cues"] = cues
    used_mode = render.render_clip(
        source["path"], candidate["start"], candidate["end"], out_render,
        config.TARGET_W, config.TARGET_H, **render_kwargs,
    )
    report("копирую в папку экспорта", 90)
    slug = media.safe_slug(candidate["title"] or f"clip-{candidate_id}")
    folder_name = f"c{candidate_id:03d}_{slug}"
    export_dir = Path(config.EXPORT_DIR) / folder_name
    if export_dir.exists():
        shutil.rmtree(export_dir, ignore_errors=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_render, export_dir / "short.mp4")
    (export_dir / "title.txt").write_text((candidate["title"] or "").strip() + "\n", encoding="utf-8")
    (export_dir / "description.txt").write_text((candidate["description"] or candidate["text"] or "").strip() + "\n", encoding="utf-8")
    (export_dir / "upload.txt").write_text(
        "Ручная загрузка на YouTube Shorts:\n"
        f"1. Загрузите short.mp4 ({config.TARGET_W}×{config.TARGET_H}).\n"
        "2. Заголовок возьмите из title.txt (добавьте #shorts, если его нет).\n"
        "3. Описание — из description.txt.\n"
        "4. После публикации отметьте клип как «Опубликован» в веб-интерфейсе и внесите статистику через 72 часа.\n",
        encoding="utf-8",
    )
    export_path = config.store_path(export_dir)
    _upd_candidate(candidate_id, render_path=f"renders/c{candidate_id}.mp4",
                   export_path=export_path, render_mode=used_mode, status="exported")
    report("экспорт готов", 100)
    return {"candidate_id": candidate_id, "export_dir": str(export_dir), "render_mode": used_mode,
            "url": config.export_web_url(candidate_id, export_path)}


def render_preview_job(candidate_id: int, progress: ProgressCb | None = None) -> dict[str, Any]:
    try:
        path = generate_preview(candidate_id, progress)
        return {"candidate_id": candidate_id, "preview": path.name}
    except Exception:
        _upd_candidate(candidate_id, preview_pending=0)
        raise


# ---------------------------------------------------------------------------
# Ревью / публикация / статистика
# ---------------------------------------------------------------------------
def set_candidate(candidate_id: int, new_status: str | None = None,
                  title: str | None = None, notes: str | None = None) -> dict[str, Any]:
    with db.db() as conn:
        row = conn.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        if not row:
            raise ValueError(f"Кандидат #{candidate_id} не найден")
        cur_status = row["status"]
        fields: dict[str, Any] = {}
        if title is not None:
            fields["title"] = title.strip()[:160]
            fields["description"] = F.make_description(row["text"] or "", row["hashtags"] or "") if row["text"] else ""
        if notes is not None:
            fields["notes"] = notes.strip()[:1000]
        if new_status is not None and new_status != cur_status:
            if cur_status in ("exported", "published"):
                raise RuntimeError("Клип уже экспортирован/опубликован — статус ревью менять нельзя.")
            if new_status not in ("candidate", "approved", "rejected"):
                raise RuntimeError("Недопустимый статус.")
            fields["status"] = new_status
        _upd_candidate(candidate_id, **fields)
    return {"candidate_id": candidate_id, "status": fields.get("status", cur_status)}


def mark_published(candidate_id: int, published_at: str | None = None, url: str | None = None) -> dict[str, Any]:
    with db.db() as conn:
        cand = conn.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        if not cand:
            raise ValueError(f"Кандидат #{candidate_id} не найден")
        if cand["status"] != "exported":
            raise RuntimeError("Сначала экспортируйте клип (статус должен быть «экспортирован»).")
        pub_date = (published_at or date.today().isoformat()).strip() or date.today().isoformat()
        try:
            date.fromisoformat(pub_date[:10])
        except ValueError:
            raise RuntimeError("Дата публикации должна быть в формате YYYY-MM-DD.")
        pub_date = pub_date[:10]
        conn.execute(
            "INSERT INTO publications(candidate_id, published_at, url) VALUES(?,?,?) "
            "ON CONFLICT(candidate_id) DO UPDATE SET published_at=excluded.published_at, url=excluded.url",
            (candidate_id, pub_date, (url or "").strip() or None),
        )
        conn.execute("UPDATE candidates SET status='published', updated_at=? WHERE id=?", (db.now(), candidate_id))
    return {"candidate_id": candidate_id, "status": "published", "published_at": pub_date}


def _to_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        raise RuntimeError("Ожидалось целое неотрицательное число.")


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        raise RuntimeError("Ожидалось число.")


def save_stats(candidate_id: int, payload: dict[str, Any]) -> dict[str, Any]:
    with db.db() as conn:
        cand = conn.execute("SELECT * FROM candidates WHERE id=?", (candidate_id,)).fetchone()
        if not cand:
            raise ValueError(f"Кандидат #{candidate_id} не найден")
        if cand["status"] != "published":
            raise RuntimeError("Статистику можно вносить только для опубликованных клипов.")
        row = conn.execute("SELECT * FROM publications WHERE candidate_id=?", (candidate_id,)).fetchone()
        if not row:
            raise RuntimeError("Публикация не найдена.")
        pub_date = payload.get("published_at")
        if pub_date:
            try:
                date.fromisoformat(str(pub_date)[:10])
                pub_date = str(pub_date)[:10]
            except ValueError:
                raise RuntimeError("Дата публикации должна быть в формате YYYY-MM-DD.")
        else:
            pub_date = row["published_at"]
        views = _to_int(payload.get("views", row["views"]))
        avg = _to_float(payload.get("avg_view_pct", row["avg_view_pct"]))
        likes = _to_int(payload.get("likes", row["likes"]))
        comments = _to_int(payload.get("comments", row["comments"]))
        shares = _to_int(payload.get("shares", row["shares"]))
        subs = _to_int(payload.get("subs_gained", row["subs_gained"]))
        url = payload.get("url", row["url"])
        conn.execute(
            "UPDATE publications SET published_at=?, url=?, views=?, avg_view_pct=?, likes=?, comments=?, "
            "shares=?, subs_gained=?, stats_updated_at=? WHERE candidate_id=?",
            (pub_date, (url or None), views, avg, likes, comments, shares, subs, db.now(), candidate_id),
        )
    outcome = ranker.publication_outcomes().get(candidate_id)
    if outcome and views is not None:
        outcome = {**outcome, "target": round(outcome["target"], 3)}
    return {"candidate_id": candidate_id, "saved": True, "outcome": outcome}


# ---------------------------------------------------------------------------
# Сохранение / удаление проекта
# ---------------------------------------------------------------------------
_PROJECT_FORMAT = "shorts-cutter-project"
_ARCHIVE_VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


def _archive_default_name(source_id: int, source_name: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = media.safe_slug(Path(source_name or "").stem or f"source-{source_id}", 24)
    return f"shorts_project_s{source_id}_{stem}_{stamp}.zip"


def _unique_archive_path(folder: Path, filename: str) -> Path:
    path = folder / filename
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for i in range(2, 1000):
        cand = folder / f"{stem}_{i}{suffix}"
        if not cand.exists():
            return cand
    raise RuntimeError("Не удалось подобрать свободное имя для архива проекта.")


def _write_zip_entry(zf: zipfile.ZipFile, file_path: Path, arcname: str) -> None:
    compress = (zipfile.ZIP_STORED if file_path.suffix.lower() in _ARCHIVE_VIDEO_SUFFIXES
                else zipfile.ZIP_DEFLATED)
    zf.write(file_path, arcname, compress_type=compress)


def save_project(source_id: int, dest: str | Path | None = None,
                 include_source: bool = False) -> dict[str, Any]:
    """Сохраняет проект источника (после анализа и ревью) в ZIP-архив.

    В архив входят project.json (источник, все кандидаты со статусами, скорами,
    объяснениями, признаками и статистикой публикаций), README.txt и папки
    экспортированных клипов. По желанию (include_source=True) — исходное видео.
    dest=None — сохранить в data/projects; иначе — в указанный путь/папку.
    """
    from . import jobs  # локальный импорт, чтобы избежать циклической зависимости

    with db.db() as conn:
        src_row = conn.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
        if not src_row:
            raise ValueError(f"Источник #{source_id} не найден")
        cand_rows = conn.execute(
            'SELECT c.*, p.published_at, p.url, p.views, p.avg_view_pct, p.likes, p.comments, '
            "p.shares, p.subs_gained, p.stats_updated_at "
            "FROM candidates c LEFT JOIN publications p ON p.candidate_id=c.id "
            "WHERE c.source_id=? ORDER BY COALESCE(c.score, 0) DESC, c.id ASC",
            (source_id,),
        ).fetchall()
    source = dict(src_row)
    rows = [dict(r) for r in cand_rows]

    if source.get("status") in ("queued", "processing"):
        raise RuntimeError("Источник ещё обрабатывается — дождитесь завершения анализа.")
    active = jobs.active_jobs()
    if any(j.get("kind") == "analyze" and j.get("ref_id") == source_id for j in active):
        raise RuntimeError("Источник ещё обрабатывается — дождитесь завершения анализа.")
    cand_ids = {int(r["id"]) for r in rows}
    if any(j.get("kind") in ("preview", "export") and j.get("ref_id") in cand_ids for j in active):
        raise RuntimeError("По проекту ещё идёт превью или экспорт — дождитесь завершения задачи.")

    source_path = Path(source["path"]) if source.get("path") else None
    source_file: Path | None = None
    if source_path is not None:
        try:
            if source_path.is_file():
                source_file = source_path.resolve()
        except OSError:
            source_file = None

    default_name = _archive_default_name(source_id, source.get("filename") or "")
    if dest is not None and not str(dest).strip():
        dest = None
    if dest is None:
        config.PROJECT_DIR.mkdir(parents=True, exist_ok=True)
        target = _unique_archive_path(config.PROJECT_DIR, default_name)
    else:
        target = Path(str(dest)).expanduser()
        if target.is_dir():
            target = _unique_archive_path(target, default_name)
        else:
            if target.suffix.lower() != ".zip":
                target = target.with_name(target.name + ".zip")
            target.parent.mkdir(parents=True, exist_ok=True)
        target = target.resolve()
    if target.is_dir():
        raise RuntimeError("Для архива нужен файл .zip, а не каталог.")

    data_root = config.DATA_DIR.resolve()
    counts = {st: 0 for st in ("candidate", "approved", "rejected", "exported", "published")}
    clip_dirs_count = 0
    clip_files: list[tuple[Path, str]] = []
    cand_payload: list[dict[str, Any]] = []
    for r in rows:
        status = r.get("status") or "candidate"
        counts[status] = counts.get(status, 0) + 1
        export_rel = r.get("export_path")
        clip_arc: str | None = None
        if export_rel:
            try:
                export_abs = config.resolve_stored_path(export_rel).resolve()
                export_root = Path(config.EXPORT_DIR).resolve()
                allowed = (data_root in export_abs.parents or export_root in export_abs.parents
                           or export_abs.name.startswith(f"c{int(r['id']):03d}_"))
                if allowed and export_abs.is_dir():
                    files = sorted(p for p in export_abs.rglob("*") if p.is_file())
                    if files:
                        clip_arc = f"clips/{export_abs.name}"
                        clip_dirs_count += 1
                        for fp in files:
                            rel = fp.relative_to(export_abs).as_posix()
                            clip_files.append((fp, f"{clip_arc}/{rel}"))
            except OSError:
                clip_arc = None
        pub = None
        if r.get("published_at") is not None or r.get("stats_updated_at"):
            pub = {k: r.get(k) for k in ("published_at", "url", "views", "avg_view_pct", "likes",
                                         "comments", "shares", "subs_gained", "stats_updated_at")}
        cand_payload.append({
            "id": r["id"],
            "source_id": r["source_id"],
            "start": r["start"],
            "end": r["end"],
            "duration": r["duration"],
            "text": r.get("text") or "",
            "title": r.get("title") or "",
            "hashtags": r.get("hashtags") or "",
            "description": r.get("description") or "",
            "score": r.get("score"),
            "heuristic_score": r.get("heuristic_score"),
            "ml_score": r.get("ml_score"),
            "llm_score": r.get("llm_score"),
            "factors": db.loads(r.get("factors"), {}) or {},
            "reasons": db.loads(r.get("reasons"), []) or [],
            "features": db.loads(r.get("features"), {}) or {},
            "words": db.loads(r.get("words_json"), []) or [],
            "subtitles": db.loads(r.get("subtitles_json"), None),
            "status": status,
            "notes": r.get("notes") or "",
            "preview_path": r.get("preview_path"),
            "render_path": r.get("render_path"),
            "export_path": export_rel,
            "render_mode": r.get("render_mode"),
            "created_at": r.get("created_at"),
            "updated_at": r.get("updated_at"),
            "publication": pub,
            "clip_in_archive": clip_arc,
        })

    include_source = bool(include_source) and source_file is not None
    src_arc: str | None = None
    if include_source and source_file is not None:
        src_arc = "source/" + media.safe_filename(source.get("filename") or source_file.name)
    source_payload = {k: source.get(k) for k in (
        "id", "filename", "path", "sha256", "duration", "width", "height", "fps", "language",
        "clip_mode", "clip_limit", "backend", "status", "progress", "error", "created_at", "analyzed_at",
    )}
    try:
        source_payload["size_bytes"] = source_file.stat().st_size if source_file else None
    except OSError:
        source_payload["size_bytes"] = None
    source_payload["video_in_archive"] = src_arc
    project = {
        "format": _PROJECT_FORMAT,
        "version": 1,
        "saved_at": db.now(),
        "source": source_payload,
        "counts": {"total": len(cand_payload), **counts, "clips_in_archive": clip_dirs_count},
        "candidates": cand_payload,
    }
    saved_local = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    readme = "\n".join([
        "Shorts Cutter — сохранённый проект",
        f"Источник: #{source_id} · {source.get('filename') or '—'}",
        f"Сохранено: {saved_local}",
        "",
        f"Кандидатов: {len(cand_payload)} "
        f"(новых {counts.get('candidate', 0)}, одобрено {counts.get('approved', 0)}, "
        f"экспортировано {counts.get('exported', 0)}, опубликовано {counts.get('published', 0)}, "
        f"отклонено {counts.get('rejected', 0)}).",
        f"Экспортированных клипов в архиве: {clip_dirs_count}.",
        f"Исходное видео: {'source/' + src_arc.split('/', 1)[1] if src_arc else 'не включено'}.",
        "",
        "Состав архива:",
        "  project.json — данные источника, все кандидаты со статусами, баллами, объяснениями,",
        "                 факторами, словами для субтитров и статистикой публикаций;",
        "  clips/<папка>/ — экспортированные short.mp4, title.txt, description.txt, upload.txt;",
        "  source/<файл> — исходное видео (если было включено при сохранении).",
        "",
        "Архив можно хранить как резервную копию результатов обработки и отбора кандидатов.",
    ]) + "\n"

    tmp = target.with_name(target.name + ".part")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("README.txt", readme)
            zf.writestr("project.json", json.dumps(project, ensure_ascii=False, indent=2))
            for fp, arc in clip_files:
                _write_zip_entry(zf, fp, arc)
            if include_source and source_file is not None and src_arc:
                _write_zip_entry(zf, source_file, src_arc)
        tmp.replace(target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    size = target.stat().st_size
    try:
        with db.db() as conn:
            cur = conn.execute(
                "INSERT INTO project_archives(source_id, filename, path, size_bytes, include_source, "
                "candidates_count, clips_count, created_at) VALUES(?,?,?,?,?,?,?,?)",
                (source_id, target.name, str(target), size, int(include_source), len(cand_payload),
                 clip_dirs_count, db.now()),
            )
            archive_id = int(cur.lastrowid)
    except Exception:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {
        "archive_id": archive_id,
        "source_id": source_id,
        "filename": target.name,
        "path": str(target),
        "size_bytes": size,
        "include_source": bool(include_source),
        "video_in_archive": src_arc is not None,
        "candidates_count": len(cand_payload),
        "clips_count": clip_dirs_count,
        "download_url": f"/api/projects/archives/{archive_id}/download",
    }


def delete_source(source_id: int) -> dict[str, Any]:
    """Удаляет источник со всеми кандидатами и созданными программой файлами.

    Исходный пользовательский файл вне data/ не трогаем; если это копия, загруженная
    в data/inbox, удаляем и её. Опубликованные клипы запрещают удаление — иначе
    потеряется статистика, на которой учится ранкер.
    """
    from . import jobs  # локальный импорт, чтобы избежать циклической зависимости

    with db.db() as conn:
        src = conn.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
        if not src:
            raise ValueError(f"Источник #{source_id} не найден")
        cand_rows = conn.execute(
            "SELECT id, preview_path, render_path, export_path, status FROM candidates WHERE source_id=?",
            (source_id,),
        ).fetchall()
    candidates = [dict(r) for r in cand_rows]
    cand_ids = {int(c["id"]) for c in candidates}
    if any(c["status"] == "published" for c in candidates):
        raise RuntimeError(
            "У источника есть опубликованные клипы — удаление отключено, чтобы не потерять статистику для ранкера."
        )
    for job in jobs.active_jobs():
        ref = job.get("ref_id")
        if (job.get("kind") == "analyze" and ref == source_id) or (
            job.get("kind") in ("preview", "export") and ref in cand_ids
        ):
            raise RuntimeError("Источник ещё обрабатывается — дождитесь завершения задачи или её остановки.")

    data_root = config.DATA_DIR.resolve()

    def _safe_unlink(path: Path) -> None:
        try:
            resolved = path.resolve()
            if data_root not in resolved.parents:
                return
            if resolved.is_file():
                resolved.unlink()
        except OSError:
            pass

    def _safe_rmtree(path: Path, allowed_cid: int | None = None) -> None:
        try:
            resolved = path.resolve()
            inside_data = data_root in resolved.parents
            generated_export = (allowed_cid is not None and resolved.parent != resolved
                                and resolved.name.startswith(f"c{int(allowed_cid):03d}_"))
            if not (inside_data or generated_export):
                return
            if resolved.is_dir():
                shutil.rmtree(resolved, ignore_errors=True)
        except OSError:
            pass

    for cid in cand_ids:
        _safe_unlink(config.PREVIEW_DIR / f"c{cid}.mp4")
        _safe_unlink(config.RENDER_DIR / f"c{cid}.mp4")
    for c in candidates:
        if c.get("preview_path"):
            _safe_unlink(config.DATA_DIR / c["preview_path"])
        if c.get("render_path"):
            _safe_unlink(config.DATA_DIR / c["render_path"])
        if c.get("export_path"):
            _safe_rmtree(config.resolve_stored_path(c["export_path"]), int(c["id"]))
    _safe_rmtree(config.WORK_DIR / f"source_{source_id}")

    src_path = Path(src["path"]) if src["path"] else None
    if src_path is not None:
        try:
            resolved = src_path.resolve()
            inbox = config.INBOX_DIR.resolve()
            if inbox in resolved.parents and resolved.is_file():
                resolved.unlink()
        except OSError:
            pass

    with db.db() as conn:
        conn.execute("DELETE FROM sources WHERE id=?", (source_id,))
        conn.execute("DELETE FROM jobs WHERE kind='analyze' AND ref_id=?", (source_id,))
        for cid in cand_ids:
            conn.execute("DELETE FROM jobs WHERE kind IN ('preview','export') AND ref_id=?", (cid,))
    return {"source_id": source_id, "deleted_candidates": len(candidates)}


def rescore_open_candidates() -> int:
    """После обучения ранкера пересчитывает скоры ещё не опубликованных клипов."""
    with db.db() as conn:
        rows = conn.execute(
            "SELECT id, heuristic_score, features, score, ml_score FROM candidates "
            "WHERE status IN ('candidate','approved','rejected','exported') AND heuristic_score IS NOT NULL"
        ).fetchall()
        updated = 0
        for r in rows:
            feats = db.loads(r["features"], None)
            if not isinstance(feats, dict):
                continue
            score, ml, _src = scoring.blend_with_ranker(float(r["heuristic_score"]), feats)
            if score != r["score"] or ml != r["ml_score"]:
                conn.execute("UPDATE candidates SET score=?, ml_score=?, updated_at=? WHERE id=?",
                             (score, ml, db.now(), r["id"]))
                updated += 1
    return updated
