"""Юнит- и интеграционные тесты (без сети, GPU, ffmpeg и Whisper)."""
from __future__ import annotations

import math
import os
import shutil
import tempfile
from pathlib import Path

# Изолированные данные для тестов — задаём ДО импорта app.*
_TMP_DATA = tempfile.mkdtemp(prefix="shorts_test_")
os.environ["SHORTS_DATA_DIR"] = _TMP_DATA

import pytest  # noqa: E402

from app import candidates as C  # noqa: E402
from app import config, db, features as F, pipeline, ranker, render, scoring, subtitles  # noqa: E402


def _words(text: str, start: float = 0.0, wps: float = 2.5) -> list[dict]:
    toks = text.split()
    step = 1.0 / wps
    out = []
    t = start
    for tok in toks:
        dur = 0.06 * len(tok) + 0.08
        out.append({"start": round(t, 3), "end": round(t + dur, 3), "word": tok})
        t += step
    return out


STRONG = (
    "Почему ты делаешь сто дел в день, но к вечеру не можешь вспомнить ни одного результата? "
    "Ответ шокирует: твой мозг не перегружен работой, он перегружен переключениями. "
    "Каждое переключение между задачами съедает до двадцати трёх минут концентрации. "
    "Вот почему три коротких блока по сорок минут дают больше, чем восемь часов в режиме многозадачности."
)
WEAK = (
    "И вот мы снова собрались поговорить про продуктивность. В прошлом выпуске мы обсуждали расписание и списки задач. "
    "Сегодня я хочу продолжить эту тему и рассказать ещё несколько мыслей, которые могут быть полезны. "
    "Некоторые люди используют бумажные ежедневники, а некоторые приложения."
)


# ---------------------------------------------------------------------------
# Кандидаты
# ---------------------------------------------------------------------------
def test_split_sentences_and_build_candidates():
    words = _words(STRONG, 0.0, 2.5) + _words(WEAK, 30.0, 2.5)
    total = words[-1]["end"] + 0.5
    sents = C.split_sentences(words)
    assert len(sents) >= 5
    assert sents[0]["text" if isinstance(sents[0], dict) else "text"].endswith("?") if False else sents[0].text.endswith("?")
    cands = C.build_candidates(words, total, min_dur=12, max_dur=35, target=22)
    assert cands, "должны найтись окна"
    for c in cands:
        assert 12 <= c["duration"] <= 35.05
        assert 0 <= c["start"] < c["end"] <= total + 0.01
        assert c["words"], "слова фрагмента должны сохраняться для субтитров"
        # относительные тайминги слов внутри клипа
        assert all(0 <= w["start"] < w["end"] <= c["duration"] + 0.05 for w in c["words"])


def test_fallback_without_speech():
    cands = C.build_candidates([], 75.0, min_dur=15, max_dur=58, target=32)
    assert 1 <= len(cands) <= 8
    assert all(c["duration"] <= 58.05 for c in cands)
    short = C.build_candidates([], 6.0, min_dur=15, max_dur=58, target=32)
    assert len(short) == 1 and short[0]["duration"] == 6.0
    assert C.build_candidates([], 1.0) == []


def test_nms_removes_overlapping():
    items = [
        {"start": 0, "end": 30, "score": 80},
        {"start": 2, "end": 31, "score": 70},   # почти дубль
        {"start": 40, "end": 70, "score": 60},
        {"start": 65, "end": 95, "score": 90},
    ]
    kept = C.nms(items, max_n=5, threshold=0.55)
    ids = [(k["start"], k["end"]) for k in kept]
    assert (0, 30) in ids and (65, 95) in ids
    assert (2, 31) not in ids
    # (40,70) пересекается с (65,95) на 5/30 < 0.55 — остаётся
    assert (40, 70) in ids
    assert len(C.nms(items, max_n=2, threshold=0.55)) == 2
    assert kept[0]["score"] >= kept[1]["score"]


def _long_word_stream(n_sent: int = 5, sec_per_sent: float = 20.0) -> list[dict]:
    words: list[dict] = []
    for s in range(n_sent):
        tokens = ["слово"] * 27 + ["конец?"]
        words += _words(" ".join(tokens), start=s * sec_per_sent, wps=1.4)
    return words


def test_full_coverage_candidates_cover_whole_video():
    words = _long_word_stream(5, 20.0)
    total = 100.0
    cands = C.build_coverage_candidates(words, total, min_dur=15, max_dur=58, target=32)
    sent_ends = {round(s.end, 3) for s in C.split_sentences(words)}
    assert len(cands) == 3
    assert cands[0]["start"] == 0.0 and cands[-1]["end"] == total
    for a, b in zip(cands, cands[1:]):
        assert a["end"] == b["start"], "соседние клипы стыкуются без пропусков и наложений"
    for c in cands:
        assert 15 <= c["duration"] <= 58.0
        assert c["text"] and c["words"]
        assert abs((c["end"] - c["start"]) - c["duration"]) < 0.002
        assert all(0 <= w["start"] < w["end"] <= c["duration"] + 0.02 for w in c["words"])
    assert round(sum(c["duration"] for c in cands), 1) == total
    # внутренние границы по возможности стоят на конце предложения
    assert all(c["end"] in sent_ends for c in cands[:-1])

    # без речи — последовательные окна на весь хронометраж
    silent = C.build_coverage_candidates([], 75.0, min_dur=15, max_dur=58, target=32)
    assert len(silent) == 2
    assert [s["start"] for s in silent] == [0.0, 37.5] and silent[-1]["end"] == 75.0
    assert all(s["text"] == "" and s["words"] == [] for s in silent)
    # короткое видео — один клип на всё; слишком короткое (<4 с) — пусто, как и в авто-режиме
    short = C.build_coverage_candidates([], 12.0, 15, 58, 32)
    assert len(short) == 1 and short[0]["start"] == 0.0 and short[0]["end"] == 12.0
    assert C.build_coverage_candidates([], 3.0, 15, 58, 32) == []
    # длинное видео: каждый клип в пределах max_dur, суммарно весь хронометраж
    long = C.build_coverage_candidates([], 1000.0, 15, 58, 32)
    assert long[0]["start"] == 0.0 and long[-1]["end"] == 1000.0
    assert all(15 <= c["duration"] <= 58.0 for c in long)
    assert all(a["end"] == b["start"] for a, b in zip(long, long[1:]))
    assert abs(sum(c["duration"] for c in long) - 1000.0) < 0.01


def test_normalize_clip_options():
    assert pipeline.normalize_clip_options() == ("auto", None)
    assert pipeline.normalize_clip_options("auto", 5) == ("auto", None)
    assert pipeline.normalize_clip_options("full", 7) == ("full", None)
    assert pipeline.normalize_clip_options("count", "5") == ("count", 5)
    assert pipeline.normalize_clip_options("COUNT", config.CLIP_LIMIT_MAX) == ("count", config.CLIP_LIMIT_MAX)
    for mode, limit in [("bogus", None), ("count", None), ("count", ""), ("count", 0), ("count", -3),
                        ("count", "abc"), ("count", 1.5), ("count", config.CLIP_LIMIT_MAX + 1)]:
        with pytest.raises(ValueError):
            pipeline.normalize_clip_options(mode, limit)


# ---------------------------------------------------------------------------
# Признаки и скоринг
# ---------------------------------------------------------------------------
def test_features_strong_beats_weak():
    w_strong = _words(STRONG, 0.0, 2.5)
    dur_strong = w_strong[-1]["end"] + 0.2
    w_weak = _words(WEAK, 0.0, 2.5)
    dur_weak = w_weak[-1]["end"] + 0.2

    fs = F.extract_features(STRONG, w_strong, dur_strong)
    fw = F.extract_features(WEAK, w_weak, dur_weak)

    assert fs["hook_score"] > 70
    assert fw["hook_score"] < 45
    assert fs["anaphora_start"] == 0
    assert fw["anaphora_start"] == 1
    assert fs["curiosity_score"] > fw["curiosity_score"]
    assert fs["payoff_hits"] >= 1
    assert fw["payoff_hits"] == 0

    rs = scoring.full_score(STRONG, w_strong, dur_strong, None, use_llm=False)
    rw = scoring.full_score(WEAK, w_weak, dur_weak, None, use_llm=False)
    assert rs["score"] > rw["score"] + 18
    assert rs["heuristic_score"] == rs["score"]
    assert any("хук" in r.lower() or "вопрос" in r.lower() for r in rs["reasons"])
    assert any("обрыв" in r.lower() or "продолжен" in r.lower() or "крюч" in r.lower() for r in rw["reasons"])


def test_audio_stats_silence():
    import numpy as np
    sr = 16000
    t = np.arange(sr * 10) / sr
    speech = 0.25 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    speech[: sr * 3] = 0.0  # 3 секунды тишины
    stats = F.audio_stats(speech, sr, 0.0, 10.0)
    assert stats is not None
    assert 0.25 <= stats["silence_ratio"] <= 0.4
    assert stats["mean_rms"] > 0.05
    assert F.audio_stats(None, sr, 0, 5) is None


def test_title_hashtags_description():
    title = F.make_title(STRONG)
    assert title.startswith("Почему ты делаешь")
    assert not title.endswith(".")
    assert len(title) <= 80
    tags = F.make_hashtags(STRONG)
    assert tags.startswith("#shorts")
    assert 2 <= len(tags.split()) <= 4
    desc = F.make_description(STRONG, tags)
    assert STRONG in desc and tags in desc


# ---------------------------------------------------------------------------
# Субтитры
# ---------------------------------------------------------------------------
def test_chunk_words_and_ass():
    words = [
        {"start": 0.0, "end": 0.3, "word": "Почему"},
        {"start": 0.35, "end": 0.6, "word": "это"},
        {"start": 0.65, "end": 0.95, "word": "работает?"},
        {"start": 1.6, "end": 1.9, "word": "Секрет"},
        {"start": 1.95, "end": 2.3, "word": "прост."},
    ]
    chunks = subtitles.chunk_words(words)
    assert len(chunks) >= 2
    assert chunks[0]["words"][0]["word"] == "Почему"
    ass = subtitles.build_ass(words, "Почему это работает?", 5.0, 1080, 1920)
    assert "[Events]" in ass and "Style: Caption" in ass and "Style: Hook" in ass
    assert "Dialogue: 1,0:00:00.00,0:00:05.00,Hook" in ass
    dialogues = [ln for ln in ass.splitlines() if ln.startswith("Dialogue: 0,")]
    assert len(dialogues) == len(chunks)
    assert "ПОЧЕМУ" in ass and "СЕКРЕТ" in ass
    assert r"{\c&H0000E6FF&}" in ass  # жёлтый акцент на сильном слове
    # заголовок-хук обрезается до двух строк
    long_ass = subtitles.build_ass([], "Очень длинный заголовок " * 8, 4.0, 540, 960)
    hook_line = [ln for ln in long_ass.splitlines() if ln.startswith("Dialogue: 1,")][0]
    assert hook_line.count(r"\N") <= 1
    # фигурные скобки из текста вычищаются
    bad = subtitles.build_ass([{"start": 0, "end": 1, "word": "{evil}\\N"}], "", 2.0, 540, 960)
    assert "EVIL" in bad and "{evil}" not in bad


# ---------------------------------------------------------------------------
# Траектория кропа
# ---------------------------------------------------------------------------
def test_crop_trajectory_bounds_and_smoothing():
    import numpy as np
    points = [{"t": 0.0, "cx": 0.2}, {"t": 2.0, "cx": 0.8}, {"t": 4.0, "cx": 0.8}]
    xs = render.crop_trajectory(points, src_w=1280, crop_w=406, duration=4.0, fps=30)
    assert len(xs) == 120
    assert xs.min() >= 0 and xs.max() <= 1280 - 406 + 0.01
    diffs = np.abs(np.diff(xs))
    # 220 px/с / 30 fps ≈ 7.3 px за кадр (+ запас на интерполяцию)
    assert diffs.max() < 12.0
    assert xs[-1] > xs[0] + 200
    flat = render.crop_trajectory([], 1280, 406, 2.0, 30)
    assert np.allclose(flat, (1280 - 406) / 2.0)


# ---------------------------------------------------------------------------
# БД, статусы, ранкер
# ---------------------------------------------------------------------------
@pytest.fixture()
def fresh_db():
    shutil.rmtree(config.DATA_DIR, ignore_errors=True)
    config.ensure_dirs()
    db.init_db()
    yield
    shutil.rmtree(config.DATA_DIR, ignore_errors=True)


def test_migrate_adds_clip_columns():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE sources (id INTEGER PRIMARY KEY, filename TEXT)")
        db._migrate(conn)
        db._migrate(conn)  # повторный вызов безопасен
        conn.row_factory = sqlite3.Row
        cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(sources)")}
        assert cols["clip_mode"]["notnull"] == 1 and cols["clip_mode"]["dflt_value"] == "'auto'"
        assert "clip_limit" in cols
        conn.execute("INSERT INTO sources(id, filename) VALUES(1, 'x.mp4')")
        row = conn.execute("SELECT clip_mode, clip_limit FROM sources WHERE id=1").fetchone()
        assert row["clip_mode"] == "auto" and row["clip_limit"] is None
    finally:
        conn.close()


def _insert_source_and_candidate(status: str = "candidate") -> int:
    with db.db() as conn:
        cur = conn.execute(
            "INSERT INTO sources(filename, path, status, created_at) VALUES(?,?,?,?)",
            ("video.mp4", "C:/nonexistent/video.mp4", "ready", db.now()),
        )
        sid = cur.lastrowid
        cur = conn.execute(
            'INSERT INTO candidates(source_id, start, "end", duration, text, title, hashtags, description, '
            "score, heuristic_score, factors, reasons, features, words_json, status, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, 0.0, 20.0, 20.0, "Почему это работает? Секрет прост.", "Почему это работает", "#shorts",
             "Почему это работает? Секрет прост.\n\n#shorts", 60.0, 60.0, "{}", "[]", "{}", "[]", status,
             db.now(), db.now()),
        )
        return int(cur.lastrowid)


def test_status_flow_and_stats(fresh_db):
    cid = _insert_source_and_candidate()
    assert pipeline.set_candidate(cid, new_status="approved")["status"] == "approved"
    # публикация без экспорта запрещена
    with pytest.raises(RuntimeError):
        pipeline.mark_published(cid)
    pipeline.set_candidate(cid, new_status="rejected")
    with pytest.raises(RuntimeError):
        pipeline.set_candidate(cid, notes="ok", new_status="published")  # недопустимый ручной статус
    pipeline.set_candidate(cid, new_status="candidate")
    pipeline.set_candidate(cid, new_status="approved", title="Новый заголовок")
    with db.db() as conn:
        conn.execute("UPDATE candidates SET status='exported', export_path='exports/x' WHERE id=?", (cid,))
        row = conn.execute("SELECT title, description FROM candidates WHERE id=?", (cid,)).fetchone()
    assert row["title"] == "Новый заголовок"
    assert row["description"].startswith("Почему это работает?")
    pub = pipeline.mark_published(cid, "2026-01-15", "https://youtube.com/shorts/abc")
    assert pub["status"] == "published"
    with pytest.raises(RuntimeError):
        pipeline.set_candidate(cid, new_status="approved")  # опубликованное не откатываем
    res = pipeline.save_stats(cid, {"views": 12000, "avg_view_pct": 85.5, "likes": 600, "comments": 40,
                                   "shares": 25, "subs_gained": 80})
    assert res["saved"] is True and res["outcome"]["percentile"] == 50.0
    with db.db() as conn:
        p = conn.execute("SELECT * FROM publications WHERE candidate_id=?", (cid,)).fetchone()
    assert p["views"] == 12000 and p["avg_view_pct"] == 85.5 and p["likes"] == 600
    # запись статистики для непубликованного запрещена
    cid2 = _insert_source_and_candidate("candidate")
    with pytest.raises(RuntimeError):
        pipeline.save_stats(cid2, {"views": 1})


def test_outcome_target_monotonic():
    low = ranker.outcome_target(1000, 40, 10, 1, 0)
    mid = ranker.outcome_target(1000, 80, 10, 1, 0)
    high = ranker.outcome_target(100000, 80, 6000, 300, 100)
    assert low < mid < high
    assert ranker.outcome_target(None, 50) is None
    assert ranker.outcome_target(0, 0, 0, 0, 0) == 0.0


def test_ranker_requires_data_and_trains(fresh_db):
    with pytest.raises(RuntimeError):
        ranker.train_ranker()

    rows = 12
    feature_rows: list[dict] = []
    with db.db() as conn:
        cur = conn.execute(
            "INSERT INTO sources(filename, path, status, created_at) VALUES(?,?,?,?)",
            ("v.mp4", "C:/v.mp4", "ready", db.now()),
        )
        sid = cur.lastrowid
        for i in range(rows):
            hook = 18.0 + i * 6.5  # 18..89.5
            duration = 20.0 + (i % 5) * 4.0
            wps = 1.8 + (i % 4) * 0.35
            feats = {
                "duration": duration, "n_words": round(wps * duration), "n_sentences": 3 + (i % 3),
                "wps": wps, "speech_ratio": 0.7 + 0.02 * (i % 5), "mean_rms": 0.05, "dynamic": 0.5,
                "silence_ratio": 0.2 - 0.01 * (i % 4), "q_marks": 1 + (i % 2), "exclamations": i % 3,
                "digits": i % 4, "curiosity_score": hook - 5, "emotion_score": hook - 10,
                "hook_score": hook, "factor_scores": {"hook": hook, "curiosity": hook - 5, "emotion": hook - 10},
            }
            feature_rows.append(feats)
            cur = conn.execute(
                'INSERT INTO candidates(source_id, start, "end", duration, text, title, score, heuristic_score, '
                "features, words_json, status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (sid, float(i * 10), float(i * 10 + duration), duration, "текст", f"Клип {i}", hook, hook,
                 db_json(feats), "[]", "exported", db.now(), db.now()),
            )
            cid = cur.lastrowid
            views = int(150 * math.exp(i * 0.33) + 40 * (i % 3))
            conn.execute(
                "INSERT INTO publications(candidate_id, published_at, views, avg_view_pct, likes, comments, shares) "
                "VALUES(?,?,?,?,?,?,?)",
                (cid, "2026-01-01", views, 45.0 + i * 2.5, int(views * 0.04), int(views * 0.004), int(views * 0.002)),
            )
    # один открытый кандидат — должен пересчитаться после обучения
    open_id = None
    with db.db() as conn:
        cur = conn.execute(
            'INSERT INTO candidates(source_id, start, "end", duration, text, title, score, heuristic_score, '
            "features, words_json, status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, 0, 25, 25, "текст", "Открытый", 50.0, 50.0, db_json({"hook_score": 80, "factor_scores": {"hook": 80}}),
             "[]", "candidate", db.now(), db.now()),
        )
        open_id = cur.lastrowid

    meta = ranker.train_ranker()
    assert meta["n_samples"] == rows
    assert meta["cv_spearman"] is not None and meta["cv_spearman"] > 0.3
    assert ranker.ARTIFACT_PATH.exists()
    info = ranker.ranker_info()
    assert info["active"] is True and info["n_samples"] == rows

    hi = ranker.predict_ml_score(feature_rows[-1])
    lo = ranker.predict_ml_score(feature_rows[0])
    assert hi is not None and lo is not None and hi > lo
    with db.db() as conn:
        row = conn.execute("SELECT score, ml_score FROM candidates WHERE id=?", (open_id,)).fetchone()
    assert row["ml_score"] is not None
    assert abs(row["score"] - (0.5 * 50.0 + 0.5 * row["ml_score"])) < 0.11


def db_json(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Удаление источника
# ---------------------------------------------------------------------------
def test_delete_source_removes_db_and_generated_files(fresh_db, tmp_path):
    src_id, cid = 500001, 600001
    external = tmp_path / "user_video.mp4"
    external.write_bytes(b"external")
    inbox_file = config.INBOX_DIR / "uploaded.mp4"
    inbox_file.write_bytes(b"uploaded")
    preview = config.PREVIEW_DIR / f"c{cid}.mp4"
    render = config.RENDER_DIR / f"c{cid}.mp4"
    export_dir = config.EXPORT_DIR / "c600001_test"
    work_dir = config.WORK_DIR / f"source_{src_id}"
    for f in (preview, render):
        f.write_bytes(b"mp4")
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "short.mp4").write_bytes(b"mp4")
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "audio.wav").write_bytes(b"wav")

    with db.db() as conn:
        conn.execute(
            "INSERT INTO sources(id, filename, path, status, created_at) VALUES(?,?,?,?,?)",
            (src_id, "uploaded.mp4", str(inbox_file), "ready", db.now()),
        )
        conn.execute(
            'INSERT INTO candidates(id, source_id, start, "end", duration, preview_path, render_path, '
            "export_path, status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (cid, src_id, 0.0, 20.0, 20.0, f"previews/c{cid}.mp4", f"renders/c{cid}.mp4",
             f"exports/{export_dir.name}", "exported", db.now(), db.now()),
        )
        conn.execute(
            "INSERT INTO jobs(kind, ref_id, status, progress, created_at) VALUES(?,?,?,?,?)",
            ("analyze", src_id, "done", "готово", db.now()),
        )

    res = pipeline.delete_source(src_id)
    assert res == {"source_id": src_id, "deleted_candidates": 1}
    with db.db() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM sources WHERE id=?", (src_id,)).fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM candidates WHERE source_id=?", (src_id,)).fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM jobs WHERE ref_id=?", (src_id,)).fetchone()["n"] == 0
    assert not preview.exists() and not render.exists()
    assert not export_dir.exists() and not work_dir.exists()
    assert not inbox_file.exists(), "копия, загруженная в data/inbox, должна удаляться"
    assert external.exists(), "исходный файл пользователя вне data/ не трогаем"

    # повторное удаление — понятная ошибка 404-уровня
    with pytest.raises(ValueError):
        pipeline.delete_source(src_id)


def test_delete_source_protects_published_and_active(fresh_db, tmp_path):
    src_id, cid = 500002, 600002
    source_file = tmp_path / "v.mp4"
    source_file.write_bytes(b"video")
    with db.db() as conn:
        conn.execute(
            "INSERT INTO sources(id, filename, path, status, created_at) VALUES(?,?,?,?,?)",
            (src_id, "v.mp4", str(source_file), "ready", db.now()),
        )
        conn.execute(
            'INSERT INTO candidates(id, source_id, start, "end", duration, status, created_at, updated_at) '
            "VALUES(?,?,?,?,?,?,?,?)",
            (cid, src_id, 0.0, 20.0, 20.0, "published", db.now(), db.now()),
        )
    with pytest.raises(RuntimeError):
        pipeline.delete_source(src_id)
    with db.db() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM sources WHERE id=?", (src_id,)).fetchone()["n"] == 1

    # неопубликованный источник, но по нему идёт активная задача
    with db.db() as conn:
        conn.execute("UPDATE candidates SET status='candidate' WHERE id=?", (cid,))
        conn.execute(
            "INSERT INTO jobs(kind, ref_id, status, progress, created_at) VALUES(?,?,?,?,?)",
            ("export", cid, "running", "рендер", db.now()),
        )
    with pytest.raises(RuntimeError):
        pipeline.delete_source(src_id)
    with db.db() as conn:
        conn.execute("UPDATE jobs SET status='done' WHERE ref_id=?", (cid,))
    assert pipeline.delete_source(src_id)["deleted_candidates"] == 1


# ---------------------------------------------------------------------------
# Сохранение проекта в ZIP
# ---------------------------------------------------------------------------
def test_save_project_archive_contents_and_delete_keeps_zip(fresh_db, tmp_path):
    import json
    import zipfile

    src_id, c_exp, c_app, c_pub = 500010, 600010, 600011, 600012
    video = tmp_path / "исходник.mp4"
    video.write_bytes(b"video-bytes")
    export_rel = "exports/c600010_test_slug"
    export_dir = config.DATA_DIR / export_rel
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "short.mp4").write_bytes(b"mp4-export")
    (export_dir / "title.txt").write_text("Заголовок\n", encoding="utf-8")
    (export_dir / "description.txt").write_text("Описание\n", encoding="utf-8")
    pub_rel = "exports/c600012_pub_slug"
    pub_dir = config.DATA_DIR / pub_rel
    pub_dir.mkdir(parents=True, exist_ok=True)
    (pub_dir / "short.mp4").write_bytes(b"mp4-pub")

    with db.db() as conn:
        conn.execute(
            "INSERT INTO sources(id, filename, path, sha256, status, created_at) VALUES(?,?,?,?,?,?)",
            (src_id, video.name, str(video), "abc", "ready", db.now()),
        )
        rows = [
            (c_exp, src_id, "exported", export_rel, '{"hook": 80}', '["сильный хук"]',
             '[{"start": 0.0, "end": 0.5, "word": "Привет"}]'),
            (c_app, src_id, "approved", None, '{"hook": 50}', '[]', "[]"),
            (c_pub, src_id, "published", pub_rel, '{"hook": 70}', '[]', "[]"),
        ]
        for cid, sid, status, eref, factors, reasons, words in rows:
            conn.execute(
                'INSERT INTO candidates(id, source_id, start, "end", duration, text, title, hashtags, description, '
                "score, heuristic_score, factors, reasons, features, words_json, export_path, status, notes, "
                "created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (cid, sid, 0.0, 20.0, 20.0, f"Текст {cid}", f"Клип {cid}", "#shorts", "Описание",
                 75.0, 75.0, factors, reasons, "{}", words, eref, status, "заметка", db.now(), db.now()),
            )
        conn.execute(
            "INSERT INTO publications(candidate_id, published_at, url, views, avg_view_pct, likes, comments, shares) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (c_pub, "2026-01-10", "https://youtube.com/shorts/x", 9000, 82.5, 300, 12, 5),
        )

    res = pipeline.save_project(src_id, include_source=True)
    archive = config.DATA_DIR / "projects" / res["filename"]
    assert res["path"] == str(archive) and archive.exists()
    assert res["size_bytes"] == archive.stat().st_size
    assert res["include_source"] is True and res["video_in_archive"] is True
    assert res["candidates_count"] == 3 and res["clips_count"] == 2
    assert res["download_url"] == f"/api/projects/archives/{res['archive_id']}/download"

    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        assert {"README.txt", "project.json", f"source/{video.name}",
                "clips/c600010_test_slug/short.mp4", "clips/c600010_test_slug/title.txt",
                "clips/c600012_pub_slug/short.mp4"} <= names
        assert zf.read(f"source/{video.name}") == b"video-bytes"
        project = json.loads(zf.read("project.json").decode("utf-8"))
    assert project["format"] == "shorts-cutter-project"
    assert project["source"]["id"] == src_id and project["source"]["video_in_archive"] == f"source/{video.name}"
    assert project["counts"]["total"] == 3
    assert project["counts"]["exported"] == 1 and project["counts"]["approved"] == 1
    assert project["counts"]["published"] == 1 and project["counts"]["clips_in_archive"] == 2
    by_id = {c["id"]: c for c in project["candidates"]}
    assert by_id[c_exp]["clip_in_archive"] == "clips/c600010_test_slug"
    assert by_id[c_exp]["factors"] == {"hook": 80} and by_id[c_exp]["reasons"] == ["сильный хук"]
    assert by_id[c_exp]["words"] == [{"start": 0.0, "end": 0.5, "word": "Привет"}]
    assert by_id[c_exp]["notes"] == "заметка"
    assert by_id[c_app]["clip_in_archive"] is None and by_id[c_app]["publication"] is None
    assert by_id[c_pub]["publication"]["views"] == 9000
    assert by_id[c_pub]["publication"]["url"] == "https://youtube.com/shorts/x"

    # Обзор отдаёт последний архив источника и размер исходного файла
    from app import server
    ov = server.overview()
    src = next(s for s in ov["sources"] if s["id"] == src_id)
    assert src["published_count"] == 1
    assert src["source_size_bytes"] == len(b"video-bytes")
    assert src["last_archive"]["archive_id"] == res["archive_id"]
    assert src["last_archive"]["exists"] is True
    assert ov["counts"]["sources"] == 1 and ov["counts"]["published"] == 1

    # проект с опубликованным клипом удалить нельзя (статистика нужна ранкеру)...
    with pytest.raises(RuntimeError):
        pipeline.delete_source(src_id)
    # ...а после снятия публикации удаление убирает запись архива из БД, но сам сохранённый ZIP остаётся на диске
    with db.db() as conn:
        conn.execute("UPDATE candidates SET status='exported' WHERE id=?", (c_pub,))
    assert pipeline.delete_source(src_id) == {"source_id": src_id, "deleted_candidates": 3}
    assert archive.exists(), "сохранённый архив — копия пользователя, удаление проекта её не трогает"
    with db.db() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM project_archives WHERE source_id=?", (src_id,)).fetchone()["n"] == 0


def test_save_project_custom_dest_and_errors(fresh_db, tmp_path):
    import zipfile

    src_id = 500020
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    with db.db() as conn:
        conn.execute(
            "INSERT INTO sources(id, filename, path, status, created_at) VALUES(?,?,?,?,?)",
            (src_id, "video.mp4", str(video), "ready", db.now()),
        )

    backups = tmp_path / "backups"
    res = pipeline.save_project(src_id, dest=str(backups / "my_project"), include_source=False)
    target = backups / "my_project.zip"
    assert res["path"] == str(target.resolve()) and target.is_file()
    assert res["video_in_archive"] is False
    with zipfile.ZipFile(target) as zf:
        assert "project.json" in zf.namelist() and "README.txt" in zf.namelist()
        assert not any(n.startswith("source/") for n in zf.namelist())

    # существующий каталог: файл создаётся внутри него с именем по умолчанию
    res_dir = pipeline.save_project(src_id, dest=str(backups))
    dir_archive = backups / res_dir["filename"]
    assert dir_archive.is_file() and dir_archive.suffix == ".zip"
    assert res_dir["archive_id"] != res["archive_id"]

    # missing source file + include_source=True — архив создаётся без видео, без ошибки
    with db.db() as conn:
        conn.execute("UPDATE sources SET path=? WHERE id=?", (str(tmp_path / "gone.mp4"), src_id))
    res_missing = pipeline.save_project(src_id, include_source=True)
    assert res_missing["include_source"] is False and res_missing["video_in_archive"] is False

    # защита от активных задач и от архивации во время анализа
    with pytest.raises(ValueError):
        pipeline.save_project(999999)
    with db.db() as conn:
        conn.execute("UPDATE sources SET status='processing' WHERE id=?", (src_id,))
    with pytest.raises(RuntimeError):
        pipeline.save_project(src_id)
    with db.db() as conn:
        conn.execute("UPDATE sources SET status='ready' WHERE id=?", (src_id,))
        conn.execute("INSERT INTO jobs(kind, ref_id, status, created_at) VALUES('analyze',?,'running',?)",
                     (src_id, db.now()))
    with pytest.raises(RuntimeError):
        pipeline.save_project(src_id)
    with db.db() as conn:
        conn.execute("UPDATE jobs SET status='done'")
    assert pipeline.save_project(src_id)["archive_id"] > 0

    # ошибка записи (путь-файл вместо каталога) — без «осиротевших» записей в БД
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir", encoding="utf-8")
    with db.db() as conn:
        before = conn.execute("SELECT COUNT(*) AS n FROM project_archives").fetchone()["n"]
    with pytest.raises(OSError):
        pipeline.save_project(src_id, dest=str(blocker / "archive.zip"))
    with db.db() as conn:
        after = conn.execute("SELECT COUNT(*) AS n FROM project_archives").fetchone()["n"]
    assert after == before


# ---------------------------------------------------------------------------
# Режимы нарезки: заданное количество клипов и всё видео целиком
# ---------------------------------------------------------------------------
def test_process_source_clip_modes(fresh_db, tmp_path, monkeypatch):
    video = tmp_path / "modes.mp4"
    video.write_bytes(b"fake-video-for-modes")
    total = 135.0
    words: list[dict] = []
    for s in range(9):
        tokens = ["слово"] * 20 + ["конец?"]
        words += _words(" ".join(tokens), start=s * 15.0, wps=1.4)
    info = {"duration": total, "width": 1280, "height": 720, "fps": 30.0, "has_audio": True}
    monkeypatch.setattr(pipeline.media, "probe", lambda path: dict(info))
    monkeypatch.setattr(pipeline.media, "extract_audio", lambda src, out: out)
    monkeypatch.setattr(pipeline, "_load_audio_samples", lambda audio_path: (None, 0))
    monkeypatch.setattr(
        pipeline.transcribe, "transcribe",
        lambda audio_path: {"words": words, "language": "ru",
                            "backend": {"device": "cuda", "compute_type": "float16", "model": "small"}},
    )
    previews: list[int] = []
    monkeypatch.setattr(
        pipeline, "generate_preview",
        lambda cid: previews.append(int(cid)) or (tmp_path / f"p{cid}.mp4"),
    )

    # count: ровно заданное количество лучших непересекающихся клипов
    sid_count = pipeline.add_source(video, allow_duplicate=True, clip_mode="count", clip_limit=2)
    res_count = pipeline.process_source(sid_count)
    assert res_count["clip_mode"] == "count" and res_count["clip_limit"] == 2
    assert res_count["candidates"] == 2 and res_count["previews"] == 2
    assert len(previews) == 2
    with db.db() as conn:
        rows = conn.execute("SELECT * FROM candidates WHERE source_id=? ORDER BY score DESC", (sid_count,)).fetchall()
        src = conn.execute("SELECT * FROM sources WHERE id=?", (sid_count,)).fetchone()
    assert len(rows) == 2 and all(r["status"] == "candidate" for r in rows)
    assert src["status"] == "ready" and src["backend"] == "cuda/float16/small"
    assert src["clip_mode"] == "count" and src["clip_limit"] == 2

    # full: всё видео покрыто последовательными клипами без пропусков
    previews.clear()
    sid_full = pipeline.add_source(video, allow_duplicate=True, clip_mode="full")
    res_full = pipeline.process_source(sid_full)
    assert res_full["clip_mode"] == "full" and res_full["clip_limit"] is None
    expected = C.build_coverage_candidates(words, total)
    assert len(expected) == 4
    assert res_full["candidates"] == len(expected) and res_full["previews"] == len(expected)
    with db.db() as conn:
        rows = conn.execute(
            'SELECT start, "end", duration, title, text FROM candidates WHERE source_id=? ORDER BY start',
            (sid_full,),
        ).fetchall()
        src = conn.execute("SELECT * FROM sources WHERE id=?", (sid_full,)).fetchone()
    assert len(rows) == len(expected)
    assert rows[0]["start"] == 0.0 and rows[-1]["end"] == total
    assert all(a["end"] == b["start"] for a, b in zip(rows, rows[1:]))
    assert all(15 <= r["duration"] <= 58.0 for r in rows)
    assert all(r["title"] and r["text"] for r in rows)
    assert src["clip_mode"] == "full" and src["clip_limit"] is None

    # auto: прежнее поведение (до MAX_CANDIDATES) и настройки по умолчанию
    previews.clear()
    sid_auto = pipeline.add_source(video, allow_duplicate=True)
    res_auto = pipeline.process_source(sid_auto)
    assert res_auto["clip_mode"] == "auto" and res_auto["clip_limit"] is None
    assert 1 <= res_auto["candidates"] <= config.MAX_CANDIDATES
    assert res_auto["previews"] == min(res_auto["candidates"], config.PREVIEW_TOP_N)

    # set_clip_options меняет режим для существующего источника
    assert pipeline.set_clip_options(sid_auto, "count", 3) == {
        "source_id": sid_auto, "clip_mode": "count", "clip_limit": 3,
    }
    assert pipeline.set_clip_options(sid_auto, "full") == {
        "source_id": sid_auto, "clip_mode": "full", "clip_limit": None,
    }
    with pytest.raises(ValueError):
        pipeline.set_clip_options(999999, "full")
    with pytest.raises(ValueError):
        pipeline.set_clip_options(sid_auto, "count", 0)
    with pytest.raises(ValueError):
        pipeline.add_source(video, allow_duplicate=True, clip_mode="count", clip_limit=0)


def test_api_accepts_clip_modes_for_add_and_upload(fresh_db, tmp_path, monkeypatch):
    import io

    from fastapi import HTTPException, UploadFile

    from app import server

    video = tmp_path / "api.mp4"
    video.write_bytes(b"v" * 2048)
    info = {"duration": 60.0, "width": 1280, "height": 720, "fps": 30.0}
    monkeypatch.setattr(pipeline.media, "probe", lambda p: dict(info))
    queued: list[int] = []
    monkeypatch.setattr(server.jobs, "enqueue_analyze", lambda sid: queued.append(sid) or 1000 + sid)

    out = server.api_add_source(server.SourcePathIn(path=str(video), clip_mode="count", clip_limit=5))
    assert out["clip_mode"] == "count" and out["clip_limit"] == 5
    assert out["job_id"] == 1000 + out["source_id"]
    ov = server.overview()
    assert ov["config"]["clip_limit_max"] == config.CLIP_LIMIT_MAX
    assert ov["config"]["max_candidates"] == config.MAX_CANDIDATES
    src = next(s for s in ov["sources"] if s["id"] == out["source_id"])
    assert src["clip_mode"] == "count" and src["clip_limit"] == 5

    # загрузка файла: multipart-поля clip_mode/clip_limit
    up_full = UploadFile(file=io.BytesIO(b"u" * 4096), filename="upload_mode.mp4")
    out2 = server.api_upload_source(up_full, clip_mode="full", clip_limit="")
    assert out2["clip_mode"] == "full" and out2["clip_limit"] is None
    # на диск файл кладётся под сгенерированным именем, исходное имя остаётся для отображения
    stored = list(config.INBOX_DIR.glob("upload_*.mp4"))
    assert stored and not (config.INBOX_DIR / "upload_mode.mp4").exists()
    up_count = UploadFile(file=io.BytesIO(b"w" * 4096), filename="upload_count.mp4")
    out3 = server.api_upload_source(up_count, clip_mode="count", clip_limit="7")
    assert out3["clip_mode"] == "count" and out3["clip_limit"] == 7
    assert len(queued) == 3
    modes = {s["filename"]: (s["clip_mode"], s["clip_limit"]) for s in server.overview()["sources"]}
    assert modes["api.mp4"] == ("count", 5)
    assert modes["upload_mode.mp4"] == ("full", None)
    assert modes["upload_count.mp4"] == ("count", 7)

    # неверные параметры — 400 и без мусора в inbox/БД
    before = {s["id"] for s in server.overview()["sources"]}
    with pytest.raises(HTTPException) as ei:
        server.api_add_source(server.SourcePathIn(path=str(video), clip_mode="count", clip_limit=0))
    assert ei.value.status_code == 400
    bad = UploadFile(file=io.BytesIO(b"x" * 4096), filename="bad_mode.mp4")
    with pytest.raises(HTTPException) as ei2:
        server.api_upload_source(bad, clip_mode="count", clip_limit="abc")
    assert ei2.value.status_code == 400
    assert not (config.INBOX_DIR / "bad_mode.mp4").exists()
    assert {s["id"] for s in server.overview()["sources"]} == before


# ---------------------------------------------------------------------------
# Проверка и установка зависимостей: ffmpeg + Whisper
# ---------------------------------------------------------------------------
def test_deps_check_reports_missing_and_ready(fresh_db, monkeypatch):
    from app import deps, transcribe

    def no_ffmpeg():
        raise RuntimeError("ffmpeg не найден.")

    monkeypatch.setattr(config, "WHISPER_DEVICE", "cpu")
    monkeypatch.setattr(config, "ffmpeg_path", no_ffmpeg)
    monkeypatch.setattr(config, "ffprobe_path", no_ffmpeg)
    monkeypatch.setattr(deps, "_whisper_package_installed", lambda engine=None: False)
    monkeypatch.setattr(deps, "_pip_available", lambda: True)
    monkeypatch.setattr(config, "WHISPER_MODEL", "medium")

    missing = deps.check_dependencies()
    assert missing["ok"] is False and missing["engine"] == "cpu"
    comps = {c["id"]: c for c in missing["components"]}
    assert set(comps) == {"ffmpeg", "whisper_cpu"}
    assert comps["ffmpeg"]["ok"] is False
    assert comps["ffmpeg"]["installable"] is (os.name == "nt")
    assert comps["ffmpeg"]["size_text"] == deps.FFMPEG_SIZE_TEXT
    assert "ffmpeg" in comps["ffmpeg"]["detail"]
    w = comps["whisper_cpu"]
    assert w["ok"] is False and w["package_ok"] is False and w["model_ok"] is False
    assert "medium" in w["title"] and "≈1.5 ГБ" in w["size_text"]
    assert "faster-whisper" in w["detail"] and "medium" in w["detail"]
    assert w["installable"] is True
    assert missing["whisper"]["package_ok"] is False and missing["ffmpeg"]["ok"] is False
    assert missing["whisper"]["engine"] == "cpu" and missing["whisper"]["component_id"] == "whisper_cpu"

    # только модель отсутствует (пакет уже стоит) — предлагается только модель
    monkeypatch.setattr(deps, "_whisper_package_installed", lambda engine=None: True)
    only_model = deps.check_dependencies()
    w2 = {c["id"]: c for c in only_model["components"]}["whisper_cpu"]
    assert w2["package_ok"] is True and w2["model_ok"] is False and w2["ok"] is False
    assert "faster-whisper" not in w2["detail"]

    # движок DirectML (AMD): свой пакет и своя ONNX-модель
    monkeypatch.setattr(config, "WHISPER_DEVICE", "directml")
    monkeypatch.setattr(deps, "_directml_runtime_ready", lambda: False)
    monkeypatch.setattr(deps, "_whisper_package_installed", lambda engine=None: False)
    monkeypatch.setattr(config, "WHISPER_MODEL", "small")
    dml = deps.check_dependencies()
    wd = {c["id"]: c for c in dml["components"]}["whisper_directml"]
    assert wd["engine"] == "directml" and wd["ok"] is False and wd["installable"] is True
    assert "DirectML" in wd["title"] and "onnxruntime-directml" in wd["detail"]
    assert "small" in wd["detail"] and "240 МБ" in wd["size_text"]
    assert dml["whisper"]["component_id"] == "whisper_directml"
    monkeypatch.setattr(deps, "_directml_runtime_ready", lambda: True)
    monkeypatch.setattr(config, "WHISPER_DEVICE", "cpu")
    monkeypatch.setattr(config, "WHISPER_MODEL", "medium")
    monkeypatch.setattr(deps, "_whisper_package_installed", lambda engine=None: True)

    # ffmpeg готов, пакет установлен, модель на месте > всё ok
    monkeypatch.setattr(config, "ffmpeg_path", lambda: r"C:\ff\ffmpeg.exe")
    monkeypatch.setattr(config, "ffprobe_path", lambda: r"C:\ff\ffprobe.exe")
    monkeypatch.setattr(
        deps, "_check_exe",
        lambda p, *a, **k: (True, "ffmpeg version 9.1" if "ffmpeg" in str(p) else "ffprobe version 9.1"),
    )
    model_dir = transcribe.local_model_dir("medium")
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.bin").write_bytes(b"m")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    ready = deps.check_dependencies()
    assert ready["ok"] is True
    assert all(c["ok"] for c in ready["components"])
    assert ready["ffmpeg"]["ffmpeg"] == r"C:\ff\ffmpeg.exe"
    assert ready["ffmpeg"]["ffprobe"] == r"C:\ff\ffprobe.exe"
    assert ready["whisper"]["ok"] and ready["whisper"]["model_ok"] and ready["whisper"]["package_ok"]
    assert all(c["installable"] for c in ready["components"])
    assert {c["id"]: c for c in ready["components"]}["ffmpeg"]["size_text"] == ""

    # найден, но не запускается — это не «готов»
    monkeypatch.setattr(deps, "_check_exe", lambda p, *a, **k: (False, "boom"))
    bad = deps.ffmpeg_status()
    assert bad["ok"] is False and "не запускается" in bad["error"] and "boom" in bad["error"]


def test_deps_component_validation(monkeypatch):
    from app import deps

    monkeypatch.setattr(config, "WHISPER_DEVICE", "cpu")
    assert deps.normalize_components(None) == []
    assert deps.normalize_components("whisper") == ["whisper_cpu"]
    assert deps.normalize_components(["Whisper", "ffmpeg", "whisper"]) == ["whisper_cpu", "ffmpeg"]
    assert deps.normalize_components(["whisper_cuda", "whisper_directml", "whisper_cpu"]) == [
        "whisper_cuda", "whisper_directml", "whisper_cpu"]
    assert deps.whisper_component_id("directml") == "whisper_directml"
    monkeypatch.setattr(config, "WHISPER_DEVICE", "directml")
    assert deps.configured_engine() == "directml" and deps.normalize_components("whisper") == ["whisper_directml"]
    for bad in (["bogus"], [""], [123], {"x": 1}, ["whisper_tpu"]):
        with pytest.raises(ValueError):
            deps.normalize_components(bad)
    with pytest.raises(ValueError):
        deps.install_dependencies([])


@pytest.mark.skipif(os.name != "nt", reason="автоустановка ffmpeg только в Windows")
def test_install_ffmpeg_downloads_and_extracts(tmp_path, monkeypatch):
    import io
    import zipfile

    from app import deps

    monkeypatch.setattr(config, "ROOT", tmp_path / "root")  # без комплектного tools/ffmpeg
    monkeypatch.setattr(config, "TOOLS_DIR", tmp_path / "tools")
    monkeypatch.setattr(config, "FFMPEG_INSTALL_DIR", tmp_path / "tools" / "ffmpeg")
    monkeypatch.setattr(config, "FFMPEG_DOWNLOAD_URL", "https://example.invalid/ffmpeg.zip")
    monkeypatch.delenv("FFMPEG_BIN", raising=False)
    monkeypatch.delenv("FFPROBE_BIN", raising=False)
    monkeypatch.setattr(config.shutil, "which", lambda name: None)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ffmpeg-9.9-essentials_build/bin/ffmpeg.exe", b"FAKE-FFMPEG")
        zf.writestr("ffmpeg-9.9-essentials_build/bin/ffprobe.exe", b"FAKE-FFPROBE")
        zf.writestr("ffmpeg-9.9-essentials_build/README.txt", "readme")
    zip_bytes = buf.getvalue()
    downloads: list[tuple[str, str]] = []

    def fake_download(url, dest, progress=None, message=""):
        downloads.append((url, message))
        assert url == "https://example.invalid/ffmpeg.zip"
        assert progress is not None
        progress(message, 0)
        progress(message, 50)
        progress(message, 100)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zip_bytes)

    monkeypatch.setattr(deps, "_download_to_file", fake_download)
    checked: list[str] = []
    monkeypatch.setattr(deps, "_check_exe", lambda p, *a, **k: checked.append(str(p)) or (True, "fake 1.0"))
    msgs: list[tuple[str, float | None]] = []

    res = deps.install_ffmpeg(progress=lambda m, p=None: msgs.append((m, p)))
    bin_dir = config.FFMPEG_INSTALL_DIR / "bin"
    assert res["ok"] is True
    assert res["ffmpeg"] == str(bin_dir / "ffmpeg.exe") and res["ffprobe"] == str(bin_dir / "ffprobe.exe")
    assert (bin_dir / "ffmpeg.exe").read_bytes() == b"FAKE-FFMPEG"
    assert (bin_dir / "ffprobe.exe").read_bytes() == b"FAKE-FFPROBE"
    assert not (bin_dir / "README.txt").exists()
    assert not (config.FFMPEG_INSTALL_DIR / "ffmpeg-download.zip").exists()
    assert len(downloads) == 1 and "ffmpeg" in downloads[0][1].lower()
    assert any("Распаковываю" in m for m, _ in msgs)
    assert any(m == "ffmpeg готов" and p == 100 for m, p in msgs)
    assert any(str(bin_dir / "ffmpeg.exe") == p for p in checked)
    # ffmpeg_path теперь находит скачанную сборку
    assert config.ffmpeg_path() == str(bin_dir / "ffmpeg.exe")
    assert config.ffprobe_path() == str(bin_dir / "ffprobe.exe")

    # повторный вызов ничего не качает
    calls: list[int] = []
    monkeypatch.setattr(deps, "_download_to_file", lambda *a, **k: calls.append(1))
    again = deps.install_ffmpeg()
    assert again["ok"] is True and not calls


def test_install_whisper_pip_and_model_with_fallback(fresh_db, monkeypatch):
    from app import deps, transcribe

    monkeypatch.setattr(config, "WHISPER_MODEL", "tiny")
    monkeypatch.setattr(config, "WHISPER_DEVICE", "cpu")
    installed = {"pkg": False}
    events: list[str] = []
    monkeypatch.setattr(deps, "_whisper_package_installed", lambda engine=None: installed["pkg"])
    monkeypatch.setattr(deps, "_pip_available", lambda: True)
    monkeypatch.setattr(deps, "reset_runtime_cache", lambda: None)

    def fake_pip(packages, progress=None, label=""):
        events.append("pip")
        if progress:
            progress("Collecting faster-whisper", None)
        installed["pkg"] = True

    monkeypatch.setattr(deps, "_pip_install", fake_pip)

    def fake_download(model, source="modelscope", progress=None, file_progress=None):
        assert model == "tiny"
        events.append(f"model:{source}")
        if source == "modelscope":
            raise RuntimeError("зеркало недоступно")
        target = transcribe.local_model_dir(model)
        target.mkdir(parents=True, exist_ok=True)
        if file_progress:
            file_progress("model.bin", 0, 1000)
            file_progress("model.bin", 500, 1000)
        (target / "model.bin").write_bytes(b"model")
        (target / "config.json").write_text("{}", encoding="utf-8")
        if file_progress:
            file_progress("model.bin", 1000, 1000)
        return target

    monkeypatch.setattr(transcribe, "download_model", fake_download)
    msgs: list[tuple[str, float | None]] = []
    res = deps.install_dependencies(["whisper_cpu"], progress=lambda m, p=None: msgs.append((m, p)))
    assert events == ["pip", "model:modelscope", "model:huggingface"]
    assert res["installed"] == ["whisper_cpu"]
    assert res["status"]["whisper"]["ok"] is True
    assert res["status"]["whisper"]["package_ok"] and res["status"]["whisper"]["model_ok"]
    assert (transcribe.local_model_dir("tiny") / "model.bin").read_bytes() == b"model"
    assert any("ModelScope" in m for m, _ in msgs) and any("Hugging Face" in m for m, _ in msgs)
    assert any("Готово" in m for m, _ in msgs)

    # всё уже установлено — ни pip, ни скачивания не запускаются
    events.clear()
    res2 = deps.install_dependencies(["whisper_cpu"])
    assert events == [] and res2["installed"] == []

    # пакет есть, модели нет — pip не трогаем, качаем только модель
    installed["pkg"] = True
    shutil.rmtree(transcribe.local_model_dir("tiny"))
    events.clear()
    monkeypatch.setattr(deps, "_pip_install", lambda *a, **k: events.append("pip"))
    res3 = deps.install_dependencies(["whisper"])
    assert events == ["model:modelscope", "model:huggingface"]
    assert res3["installed"] == ["whisper_cpu"] and res3["status"]["whisper"]["ok"]


def test_directml_engine_install_flow(monkeypatch):
    from app import deps, whisper_onnx

    monkeypatch.setattr(config, "WHISPER_MODEL", "tiny")
    monkeypatch.setattr(config, "WHISPER_DEVICE", "directml")
    state = {"pkg": False}
    events: list[str] = []
    monkeypatch.setattr(deps, "_directml_runtime_ready", lambda: state["pkg"])
    monkeypatch.setattr(deps, "_whisper_package_installed",
                        lambda engine=None: state["pkg"] if engine == "directml" else False)
    monkeypatch.setattr(deps, "_pip_available", lambda: True)
    monkeypatch.setattr(deps, "reset_runtime_cache", lambda: None)

    def fake_pip(packages, progress=None, label=""):
        events.append("pip:" + ",".join(packages))
        state["pkg"] = True

    def fake_download(model, progress=None, sources=("modelscope", "huggingface", "hf-mirror")):
        events.append(f"model:{model}")
        target = whisper_onnx.local_model_dir(model)
        (target / "onnx").mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "tokenizer.json", "onnx/encoder_model_int8.onnx",
                     "onnx/decoder_model_merged_int8.onnx"):
            (target / name).write_bytes(b"x" * 16)
        return target

    monkeypatch.setattr(deps, "_pip_install", fake_pip)
    monkeypatch.setattr(whisper_onnx, "download_model", fake_download)
    msgs: list[tuple[str, float | None]] = []
    res = deps.install_dependencies(["whisper_directml"], progress=lambda m, p=None: msgs.append((m, p)))
    assert events == ["pip:" + ",".join(deps.DIRECTML_PIP_PACKAGES), "model:tiny"]
    assert res["installed"] == ["whisper_directml"]
    assert res["status"]["engine"] == "directml"
    assert res["status"]["whisper"]["ok"] is True and res["status"]["whisper"]["component_id"] == "whisper_directml"
    assert whisper_onnx.is_model_ready("tiny") is True

    events.clear()
    again = deps.install_dependencies(["whisper_directml"])
    assert events == [] and again["installed"] == []


def test_whisper_onnx_mel_and_helpers(monkeypatch):
    import numpy as np

    from app import whisper_onnx as wo

    fb = wo._mel_filterbank()
    assert fb.shape == (80, 201) and fb.dtype == np.float32
    assert float(fb.min()) >= 0.0 and float(fb.max()) > 0.0
    mel = wo.log_mel(np.zeros(16000, dtype=np.float32))
    assert mel.shape == (80, 3000) and mel.dtype == np.float32
    assert abs(float(mel.mean()) + 1.5) < 0.05  # тишина: log10(1e-10) = -10 → (−10+4)/4 = −1.5
    t = np.linspace(0, 1, 16000, dtype=np.float32)
    tone = wo.log_mel((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    assert tone.shape == (80, 3000) and float(tone.max()) > float(mel.max())

    assert wo.repo_candidates("small") == ("onnx-community/whisper-small",)
    assert wo.repo_candidates("custom/model") == ("custom/model",)
    assert wo.choose_providers("cpu") == ["CPUExecutionProvider"]
    monkeypatch.setattr(wo, "available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert wo.choose_providers("directml")[0] == "DmlExecutionProvider"
    assert wo.choose_providers("auto")[0] == "DmlExecutionProvider"
    monkeypatch.setattr(wo, "available_providers", lambda: ["CPUExecutionProvider"])
    assert wo.choose_providers("directml") == ["CPUExecutionProvider"]


def test_download_model_file_progress(fresh_db, monkeypatch):
    from app import transcribe

    monkeypatch.setattr(config, "WHISPER_MODEL", "tiny")
    calls: list[str] = []

    def fake_dl(url, dest, progress=None):
        calls.append(dest.name)
        dest.write_bytes(b"x")
        if progress:
            progress(5, 10)
        return True

    monkeypatch.setattr(transcribe, "_download_file", fake_dl)
    seen: list[tuple[str, int, int]] = []
    target = transcribe.download_model("tiny", source="modelscope", file_progress=lambda n, d, t: seen.append((n, d, t)))
    assert target == transcribe.local_model_dir("tiny")
    assert calls == list(transcribe._MODEL_FILES)
    assert [n for n, _, _ in seen] == list(transcribe._MODEL_FILES)
    assert all(d == 5 and t == 10 for _, d, t in seen)


def test_deps_api_and_job(fresh_db, monkeypatch):
    from fastapi import HTTPException

    from app import deps, jobs, server

    monkeypatch.setattr(config, "WHISPER_DEVICE", "cpu")
    submitted: list[tuple[str, int | None]] = []
    monkeypatch.setattr(jobs, "submit", lambda kind, ref, fn: submitted.append((kind, ref)) or 321)
    assert jobs.enqueue_deps(["whisper", "ffmpeg"]) == 321
    assert submitted == [("deps", None)]
    with pytest.raises(ValueError):
        jobs.enqueue_deps(["nope"])

    fake_missing = {
        "ok": False,
        "components": [
            {"id": "ffmpeg", "title": "ffmpeg + ffprobe", "ok": False, "detail": "нет", "size_text": "≈100 МБ",
             "installable": True, "manual": None},
            {"id": "whisper_cpu", "engine": "cpu", "title": "Whisper", "ok": False, "detail": "нет",
             "size_text": "≈1.5 ГБ", "installable": True, "manual": None},
        ],
        "ffmpeg": {"ok": False},
        "whisper": {"ok": False},
    }
    status = {"value": fake_missing}
    monkeypatch.setattr(deps, "check_dependencies", lambda: status["value"])
    monkeypatch.setattr(jobs, "active_jobs", lambda: [])
    enqueued: list[list[str]] = []
    monkeypatch.setattr(jobs, "enqueue_deps", lambda comps: enqueued.append(list(comps)) or 555)

    assert server.api_deps() is fake_missing
    out = server.api_deps_install(server.DepsInstallIn(components=["ffmpeg", "whisper", "ffmpeg"]))
    assert out == {"job_id": 555, "components": ["ffmpeg", "whisper_cpu"]}
    assert enqueued[-1] == ["ffmpeg", "whisper_cpu"]
    # без списка — ставим всё недостающее (но тело запроса обязательно)
    out2 = server.api_deps_install(server.DepsInstallIn(components=None))
    assert out2 == {"job_id": 555, "components": ["ffmpeg", "whisper_cpu"]}
    with pytest.raises(HTTPException) as ei_none:
        server.api_deps_install(None)
    assert ei_none.value.status_code == 400
    # только недостающее из запрошенного
    fake_ff_ok = {
        "ok": False,
        "components": [dict(fake_missing["components"][0], ok=True, installable=True),
                       dict(fake_missing["components"][1])],
        "ffmpeg": {"ok": True}, "whisper": {"ok": False},
    }
    status["value"] = fake_ff_ok
    out3 = server.api_deps_install(server.DepsInstallIn(components=["ffmpeg", "whisper"]))
    assert out3["components"] == ["whisper_cpu"] and enqueued[-1] == ["whisper_cpu"]

    # ошибки: неизвестный компонент, нечего ставить, не устанавливается автоматически, уже идёт
    with pytest.raises(HTTPException) as ei:
        server.api_deps_install(server.DepsInstallIn(components=["bogus"]))
    assert ei.value.status_code == 400
    with pytest.raises(HTTPException) as ei2:
        server.api_deps_install(server.DepsInstallIn(components=["ffmpeg"]))
    assert ei2.value.status_code == 409
    status["value"] = {
        "ok": True,
        "components": [dict(fake_missing["components"][0], ok=True, installable=True),
                       dict(fake_missing["components"][1], ok=True, installable=True)],
        "ffmpeg": {"ok": True}, "whisper": {"ok": True},
    }
    with pytest.raises(HTTPException) as ei3:
        server.api_deps_install(server.DepsInstallIn())
    assert ei3.value.status_code == 409
    status["value"] = {
        "ok": False,
        "components": [dict(fake_missing["components"][0], ok=True),
                       dict(fake_missing["components"][1], installable=False, manual="pip install faster-whisper")],
        "ffmpeg": {"ok": True}, "whisper": {"ok": False},
    }
    with pytest.raises(HTTPException) as ei4:
        server.api_deps_install(server.DepsInstallIn(components=["whisper"]))
    assert ei4.value.status_code == 400 and "pip install faster-whisper" in ei4.value.detail
    status["value"] = fake_missing
    monkeypatch.setattr(jobs, "active_jobs", lambda: [{"kind": "deps"}])
    with pytest.raises(HTTPException) as ei5:
        server.api_deps_install(server.DepsInstallIn(components=["ffmpeg"]))
    assert ei5.value.status_code == 409 and "уже выполняется" in ei5.value.detail
    assert enqueued and len(enqueued) == 3  # попытки с ошибками не ставили задач

    assert server.JOB_KIND_LABELS["deps"]
    job = server._serialize_job({"kind": "deps", "result": None})
    assert job["kind_label"] == server.JOB_KIND_LABELS["deps"] and job["result"] is None


# ---------------------------------------------------------------------------
# Настройки: модель/устройство Whisper, папка экспорта, режим производительности
# ---------------------------------------------------------------------------
def test_settings_validation_apply_and_persistence(fresh_db, tmp_path, monkeypatch):
    from app import settings

    monkeypatch.setattr(config, "WHISPER_MODEL", "medium")
    monkeypatch.setattr(config, "WHISPER_DEVICE", "auto")
    monkeypatch.setattr(config, "EXPORT_DIR", config.DATA_DIR / "exports")
    monkeypatch.setattr(config, "PERFORMANCE_MODE", "background")
    export_dir = tmp_path / "мои клипы" / "shorts"
    assert settings.current_values() == {
        "whisper_model": "medium", "whisper_device": "auto",
        "export_dir": str((config.DATA_DIR / "exports").resolve()), "performance_mode": "background",
    }

    out = settings.update_settings({
        "whisper_model": "small",
        "whisper_device": "cuda",
        "export_dir": str(export_dir),
        "performance_mode": "maximum",
    })
    assert out["values"] == {
        "whisper_model": "small", "whisper_device": "cuda",
        "export_dir": str(export_dir.resolve()), "performance_mode": "maximum",
    }
    assert (config.WHISPER_MODEL, config.WHISPER_DEVICE, config.PERFORMANCE_MODE) == ("small", "cuda", "maximum")
    assert Path(config.EXPORT_DIR) == export_dir.resolve() and export_dir.is_dir()
    assert db.get_setting("whisper_model") == "small"
    assert db.get_setting("whisper_device") == "cuda"
    assert db.get_setting("export_dir") == str(export_dir.resolve())
    assert db.get_setting("performance_mode") == "maximum"

    # «Перезапуск»: глобальные значения сброшены, настройки читаются из БД.
    monkeypatch.setattr(config, "WHISPER_MODEL", "medium")
    monkeypatch.setattr(config, "WHISPER_DEVICE", "auto")
    monkeypatch.setattr(config, "EXPORT_DIR", config.DATA_DIR / "exports")
    monkeypatch.setattr(config, "PERFORMANCE_MODE", "background")
    loaded = settings.load_settings()
    assert loaded == out["values"]
    assert (config.WHISPER_MODEL, config.WHISPER_DEVICE, config.PERFORMANCE_MODE) == ("small", "cuda", "maximum")
    assert Path(config.EXPORT_DIR) == export_dir.resolve()

    # Частичное обновление не трогает остальные поля; пустая папка = значение по умолчанию.
    partial = settings.update_settings({"performance_mode": "background"})
    assert partial["values"]["whisper_model"] == "small"
    assert partial["values"]["whisper_device"] == "cuda"
    assert partial["values"]["performance_mode"] == "background"
    reset_export = settings.update_settings({"export_dir": ""})
    assert reset_export["values"]["export_dir"] == str((config.DATA_DIR / "exports").resolve())

    before = settings.current_values()
    for payload in (
        {"whisper_model": "bogus"},
        {"whisper_device": "tpu"},
        {"performance_mode": "turbo"},
        {"export_dir": str(tmp_path / "file.txt")},
        {"export_dir": str(Path(tmp_path.anchor))},
        {"export_dir": str(config.DATA_DIR)},
    ):
        if "export_dir" in payload and payload["export_dir"].endswith("file.txt"):
            Path(payload["export_dir"]).write_bytes(b"x")
        with pytest.raises(ValueError):
            settings.update_settings(payload)
        assert settings.current_values() == before

    info = settings.serialize_settings()
    assert info["options"]["whisper_models"] and {o["value"] for o in info["options"]["whisper_devices"]} == {"auto", "cuda", "directml", "cpu"}
    assert {o["value"] for o in info["options"]["performance_modes"]} == {"background", "maximum"}
    assert info["cpu_count"] >= 1 and info["threads_maximum"] == info["cpu_count"]


def test_settings_api_and_overview(fresh_db, monkeypatch):
    from fastapi import HTTPException

    from app import server, settings

    monkeypatch.setattr(config, "WHISPER_MODEL", "medium")
    monkeypatch.setattr(config, "WHISPER_DEVICE", "auto")
    monkeypatch.setattr(config, "EXPORT_DIR", config.DATA_DIR / "exports")
    monkeypatch.setattr(config, "PERFORMANCE_MODE", "background")

    info = server.api_settings()
    assert info["values"]["whisper_model"] == "medium"
    assert "options" in info and "model_status" in info

    updated = server.api_settings_update(server.SettingsIn(
        whisper_model="base", whisper_device="cpu", performance_mode="maximum",
    ))
    assert updated["values"]["whisper_model"] == "base"
    assert updated["values"]["whisper_device"] == "cpu"
    assert updated["values"]["performance_mode"] == "maximum"
    assert config.WHISPER_MODEL == "base" and config.WHISPER_DEVICE == "cpu" and config.PERFORMANCE_MODE == "maximum"

    ov = server.overview()
    cfg = ov["config"]
    assert cfg["whisper_model"] == "base" and cfg["whisper_device"] == "cpu"
    assert cfg["performance_mode"] == "maximum" and cfg["cpu_count"] >= 1
    assert cfg["threads_background"] == config.performance_threads("background")
    assert cfg["threads_maximum"] == config.performance_threads("maximum")

    with pytest.raises(HTTPException) as ei:
        server.api_settings_update(server.SettingsIn(whisper_device="tpu"))
    assert ei.value.status_code == 400
    assert config.WHISPER_DEVICE == "cpu"
    # пустое тело / частичное обновление допустимы
    assert server.api_settings_update(None)["values"] == settings.current_values()


def test_performance_mode_controls_threads_flags_and_whisper(monkeypatch):
    import subprocess
    import sys
    import types

    from app import transcribe

    monkeypatch.setattr(config, "cpu_count", lambda: 8)
    monkeypatch.setattr(config, "PERFORMANCE_MODE", "background")
    assert config.performance_threads() == 4
    assert config.performance_ffmpeg_threads() == 4
    flags_bg = config.process_creationflags()
    if os.name == "nt":
        assert flags_bg & 0x00004000
        assert flags_bg & int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        assert flags_bg == 0

    monkeypatch.setattr(config, "PERFORMANCE_MODE", "maximum")
    assert config.performance_threads() == 8
    assert config.performance_ffmpeg_threads() is None
    flags_max = config.process_creationflags()
    assert not (flags_max & 0x00004000)
    if os.name == "nt":
        assert flags_max == int(getattr(subprocess, "CREATE_NO_WINDOW", 0))

    # 1 ядро: даже в фоне хотя бы один поток
    monkeypatch.setattr(config, "cpu_count", lambda: 1)
    assert config.performance_threads("background") == 1

    # Whisper получает cpu_threads по режиму; ключ кеша учитывает число потоков.
    calls: list[dict] = []

    class FakeWhisperModel:
        def __init__(self, source, **kwargs):
            calls.append({"source": source, **kwargs})

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisperModel))
    monkeypatch.setattr(transcribe, "_setup_cuda_dlls", lambda: None)
    monkeypatch.setattr(transcribe, "ensure_model", lambda name: f"local/{name}")
    monkeypatch.setattr(config, "cpu_count", lambda: 8)
    monkeypatch.setattr(config, "WHISPER_MODEL", "tiny")
    monkeypatch.setattr(config, "WHISPER_DEVICE", "cpu")
    monkeypatch.setattr(config, "WHISPER_COMPUTE", "")
    transcribe.clear_model_cache()
    try:
        monkeypatch.setattr(config, "PERFORMANCE_MODE", "background")
        _, backend = transcribe.load_model()
        assert calls[-1]["cpu_threads"] == 4 and calls[-1]["num_workers"] == 1
        assert calls[-1]["device"] == "cpu" and backend["model"] == "tiny"
        transcribe.load_model()
        assert len(calls) == 1, "модель с тем же числом потоков берётся из кеша"

        monkeypatch.setattr(config, "PERFORMANCE_MODE", "maximum")
        transcribe.load_model()
        assert len(calls) == 2 and calls[-1]["cpu_threads"] == 8
        transcribe.clear_model_cache()
        transcribe.load_model()
        assert len(calls) == 3
    finally:
        transcribe.clear_model_cache()


def test_migrate_adds_subtitles_column():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE sources (id INTEGER PRIMARY KEY, filename TEXT)")
        conn.execute("CREATE TABLE candidates (id INTEGER PRIMARY KEY, text TEXT)")
        db._migrate(conn)
        db._migrate(conn)  # повторный вызов безопасен
        cols = {r[1] for r in conn.execute("PRAGMA table_info(candidates)")}
        assert "subtitles_json" in cols
        conn.execute("INSERT INTO candidates(id, text, subtitles_json) VALUES(1, 'x', '[]')")
        assert conn.execute("SELECT subtitles_json FROM candidates WHERE id=1").fetchone()[0] == "[]"
    finally:
        conn.close()


def test_custom_subtitles_cues_validation_and_ass():
    from app import subtitles

    words = [
        {"start": 0.0, "end": 0.3, "word": "Почему"},
        {"start": 0.35, "end": 0.6, "word": "это"},
        {"start": 0.65, "end": 0.95, "word": "работает?"},
        {"start": 1.6, "end": 1.9, "word": "Секрет"},
        {"start": 1.95, "end": 2.3, "word": "прост."},
    ]
    auto = subtitles.auto_cues(words, 5.0)
    assert len(auto) == len(subtitles.chunk_words(words)) >= 2
    assert auto[0]["start"] == 0.0 and auto[0]["text"].startswith("ПОЧЕМУ ЭТО")
    assert all(0 <= c["start"] < c["end"] <= 5.0 for c in auto)
    assert subtitles.auto_cues([], 5.0) == []

    norm = subtitles.normalize_cues([
        {"start": 1.5, "end": 3.0, "text": "  Секрет   прост. "},
        {"start": 0.0, "end": 1.0, "text": "Привет"},
    ], 5.0)
    assert [c["text"] for c in norm] == ["Привет", "Секрет прост."]
    assert [c["start"] for c in norm] == [0.0, 1.5]
    assert subtitles.normalize_cues([], 5.0) == []

    # Ручные фразы заменяют автосубтитры; заголовок-хук остаётся.
    ass = subtitles.build_ass(words, "Заголовок", 5.0, 1080, 1920, cues=norm)
    dialogues = [ln for ln in ass.splitlines() if ln.startswith("Dialogue: 0,")]
    assert len(dialogues) == 2
    assert "ПРИВЕТ" in dialogues[0] and "СЕКРЕТ" in dialogues[1]
    assert "ПОЧЕМУ" not in ass
    assert subtitles.ACCENT in dialogues[1]
    assert "Dialogue: 1,0:00:00.00,0:00:05.00,Hook" in ass
    # Пустой список ручных фраз = без субтитров-фраз (но заголовок-хук остаётся).
    only_hook = subtitles.build_ass(words, "Заголовок", 5.0, 540, 960, cues=[])
    assert not [ln for ln in only_hook.splitlines() if ln.startswith("Dialogue: 0,")]
    assert "Dialogue: 1," in only_hook
    # Служебные символы ASS вычищаются и в ручных фразах.
    cleaned = subtitles.build_ass([], "", 3.0, 540, 960,
                                  cues=[{"start": 0.2, "end": 1.0, "text": "{evil}\\N тест"}])
    assert "EVIL" in cleaned and "{evil}" not in cleaned

    bad_cases = [
        "not-a-list",
        [{"start": 0, "end": 1, "text": ""}],
        [{"start": 2, "end": 1, "text": "x"}],
        [{"start": -1, "end": 1, "text": "x"}],
        [{"start": 5, "end": 6, "text": "x"}],
        [{"start": 0, "end": 5.5, "text": "x"}],
        [{"start": "abc", "end": 1, "text": "x"}],
        [{"start": 0, "end": 1, "text": "x" * 200}],
        [{"start": 0, "end": 2, "text": "a"}, {"start": 1.5, "end": 3, "text": "b"}],
        [{"start": i * 0.01, "end": i * 0.01 + 0.005, "text": "x"} for i in range(subtitles.MAX_CUES + 1)],
    ]
    for cues in bad_cases:
        with pytest.raises(ValueError):
            subtitles.normalize_cues(cues, 5.0)


def test_candidate_subtitles_get_set_preview_export_and_project(fresh_db, tmp_path, monkeypatch):
    import json
    import zipfile

    src_id, cid = 500200, 600200
    source_file = tmp_path / "source.mp4"
    source_file.write_bytes(b"video")
    monkeypatch.setattr(config, "EXPORT_DIR", tmp_path / "exports")
    words = [
        {"start": 0.0, "end": 0.4, "word": "Привет"},
        {"start": 0.5, "end": 1.0, "word": "мир"},
        {"start": 2.0, "end": 2.5, "word": "Пока"},
    ]
    with db.db() as conn:
        conn.execute(
            "INSERT INTO sources(id, filename, path, status, created_at) VALUES(?,?,?,?,?)",
            (src_id, "source.mp4", str(source_file), "ready", db.now()),
        )
        conn.execute(
            'INSERT INTO candidates(id, source_id, start, "end", duration, text, title, description, '
            "words_json, status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (cid, src_id, 0.0, 10.0, 10.0, "Привет мир. Пока", "Клип", "Описание",
             json.dumps(words, ensure_ascii=False), "candidate", db.now(), db.now()),
        )

    info = pipeline.get_candidate_subtitles(cid)
    assert info["candidate_id"] == cid and info["duration"] == 10.0 and info["title"] == "Клип"
    assert info["custom"] is False
    assert info["cues"] == info["auto_cues"] and info["cues"]
    assert info["cues"][0]["text"] == "ПРИВЕТ МИР"

    custom = [
        {"start": 2.0, "end": 3.0, "text": "ВТОРАЯ ФРАЗА"},
        {"start": 0.0, "end": 1.5, "text": "Первая фраза"},
    ]
    saved = pipeline.set_candidate_subtitles(cid, cues=custom)
    assert saved["custom"] is True
    assert [c["text"] for c in saved["cues"]] == ["Первая фраза", "ВТОРАЯ ФРАЗА"]
    assert saved["auto_cues"] == info["auto_cues"]
    with db.db() as conn:
        stored = conn.execute("SELECT subtitles_json FROM candidates WHERE id=?", (cid,)).fetchone()["subtitles_json"]
    assert json.loads(stored) == saved["cues"]

    with pytest.raises(ValueError):
        pipeline.set_candidate_subtitles(cid, cues=[{"start": 2, "end": 1, "text": "плохо"}])
    with pytest.raises(ValueError):
        pipeline.set_candidate_subtitles(cid, cues=None)
    with pytest.raises(ValueError):
        pipeline.get_candidate_subtitles(999999)

    # Превью и экспорт получают сохранённые ручные субтитры.
    calls: list[dict] = []

    def fake_render(source_path, start, end, out_path, width, height, words=None, title="", subs=True,
                    mode="auto", fps=None, crf=20, preset="veryfast", progress_cb=None, cues=None):
        calls.append({"out": str(out_path), "cues": cues, "words": words, "title": title})
        Path(out_path).write_bytes(b"fake-mp4")
        if progress_cb:
            progress_cb(50.0, "кадр")
        return "fit"

    monkeypatch.setattr(pipeline.render, "render_clip", fake_render)
    pipeline.generate_preview(cid)
    assert calls[-1]["cues"] == saved["cues"]
    assert calls[-1]["title"] == "Клип"

    with db.db() as conn:
        conn.execute("UPDATE candidates SET status='approved' WHERE id=?", (cid,))
    out = pipeline.export_candidate(cid)
    assert calls[-1]["cues"] == saved["cues"]
    assert Path(out["export_dir"], "short.mp4").read_bytes() == b"fake-mp4"

    # В ZIP-проект попадает пользовательский вариант субтитров.
    archive = pipeline.save_project(src_id)
    with zipfile.ZipFile(archive["path"]) as zf:
        project = json.loads(zf.read("project.json").decode("utf-8"))
    p_cand = next(c for c in project["candidates"] if c["id"] == cid)
    assert p_cand["subtitles"] == saved["cues"]

    # Сброс к авто удаляет ручной вариант.
    reset = pipeline.set_candidate_subtitles(cid, reset=True)
    assert reset["custom"] is False and reset["cues"] == info["auto_cues"]
    with db.db() as conn:
        assert conn.execute("SELECT subtitles_json FROM candidates WHERE id=?", (cid,)).fetchone()["subtitles_json"] is None
    # Авторежим: render_clip вызывается без cues (обратная совместимость).
    pipeline.generate_preview(cid)
    assert calls[-1]["cues"] is None

    # Пока идёт превью/экспорт, менять субтитры нельзя.
    with db.db() as conn:
        conn.execute(
            "INSERT INTO jobs(kind, ref_id, status, progress, created_at) VALUES(?,?,?,?,?)",
            ("preview", cid, "running", "рендер", db.now()),
        )
    with pytest.raises(RuntimeError):
        pipeline.set_candidate_subtitles(cid, cues=custom)
    with db.db() as conn:
        conn.execute("UPDATE jobs SET status='done' WHERE ref_id=?", (cid,))


def test_subtitles_api_and_overview(fresh_db, monkeypatch):
    from fastapi import HTTPException

    from app import jobs, server

    src_id, cid = 500201, 600201
    words = [{"start": 0.0, "end": 0.4, "word": "Привет"}, {"start": 0.5, "end": 1.0, "word": "мир"}]
    with db.db() as conn:
        conn.execute(
            "INSERT INTO sources(id, filename, path, status, created_at) VALUES(?,?,?,?,?)",
            (src_id, "source.mp4", r"C:\videos\source.mp4", "ready", db.now()),
        )
        conn.execute(
            'INSERT INTO candidates(id, source_id, start, "end", duration, text, title, description, '
            "words_json, status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (cid, src_id, 0.0, 10.0, 10.0, "Привет мир", "Клип", "Описание",
             __import__("json").dumps(words, ensure_ascii=False), "exported", db.now(), db.now()),
        )
    preview_calls: list[int] = []
    export_calls: list[int] = []
    monkeypatch.setattr(jobs, "enqueue_preview", lambda candidate_id: preview_calls.append(candidate_id) or 701)
    monkeypatch.setattr(jobs, "enqueue_export", lambda candidate_id: export_calls.append(candidate_id) or 702)

    ov = server.overview()
    cand = next(c for c in ov["candidates"] if c["id"] == cid)
    assert cand["subtitles_custom"] is False
    assert cand["subtitles"][0]["text"] == "ПРИВЕТ МИР"
    assert cand["subtitles_count"] == len(cand["subtitles"]) >= 1

    info = server.api_get_subtitles(cid)
    assert info["custom"] is False and info["cues"] == info["auto_cues"]

    new_cues = [{"start": 0.0, "end": 2.0, "text": "Исправленный текст"}]
    out = server.api_set_subtitles(cid, server.SubtitlesIn(cues=new_cues))
    assert out["custom"] is True and out["cues"] == new_cues
    assert out["preview_job_id"] == 701 and out["export_job_id"] == 702
    assert preview_calls == [cid] and export_calls == [cid]

    ov2 = server.overview()
    cand2 = next(c for c in ov2["candidates"] if c["id"] == cid)
    assert cand2["subtitles_custom"] is True and cand2["subtitles"] == new_cues

    # Сброс к авто: экспорт для exported-клипа тоже перерисовывается.
    out2 = server.api_set_subtitles(cid, server.SubtitlesIn(reset=True))
    assert out2["custom"] is False and out2["cues"] == info["auto_cues"]
    assert preview_calls == [cid, cid] and export_calls == [cid, cid]

    # Ошибки: невалидные субтитры — 400, нет клипа — 404, активный рендер — 409.
    with pytest.raises(HTTPException) as ei:
        server.api_set_subtitles(cid, server.SubtitlesIn(cues=[{"start": 2, "end": 1, "text": "x"}]))
    assert ei.value.status_code == 400
    with pytest.raises(HTTPException) as ei2:
        server.api_set_subtitles(cid, server.SubtitlesIn(cues=None))
    assert ei2.value.status_code == 400
    with pytest.raises(HTTPException) as ei3:
        server.api_set_subtitles(999999, server.SubtitlesIn(reset=True))
    assert ei3.value.status_code == 404
    with pytest.raises(HTTPException) as ei4:
        server.api_get_subtitles(999999)
    assert ei4.value.status_code == 404
    with db.db() as conn:
        conn.execute(
            "INSERT INTO jobs(kind, ref_id, status, progress, created_at) VALUES(?,?,?,?,?)",
            ("export", cid, "running", "рендер", db.now()),
        )
    with pytest.raises(HTTPException) as ei5:
        server.api_set_subtitles(cid, server.SubtitlesIn(cues=new_cues))
    assert ei5.value.status_code == 409


def test_export_to_custom_dir_archive_overview_and_delete(fresh_db, tmp_path, monkeypatch):
    import zipfile

    from app import server

    src_id, cid = 500100, 600100
    source_file = tmp_path / "source.mp4"
    source_file.write_bytes(b"video")
    export_root = tmp_path / "external_exports"
    monkeypatch.setattr(config, "EXPORT_DIR", export_root)
    monkeypatch.setattr(config, "WHISPER_MODEL", "medium")

    def fake_render(source_path, start, end, out_path, width, height, words=None, title="", subs=True,
                    mode="auto", fps=None, crf=20, preset="veryfast", progress_cb=None, cues=None):
        assert str(out_path).startswith(str(config.RENDER_DIR))
        Path(out_path).write_bytes(b"rendered-mp4")
        if progress_cb:
            progress_cb(50.0, "кадр")
        return "fit"

    monkeypatch.setattr(pipeline.render, "render_clip", fake_render)
    with db.db() as conn:
        conn.execute(
            "INSERT INTO sources(id, filename, path, status, created_at) VALUES(?,?,?,?,?)",
            (src_id, "source.mp4", str(source_file), "ready", db.now()),
        )
        conn.execute(
            'INSERT INTO candidates(id, source_id, start, "end", duration, text, title, description, '
            "words_json, status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (cid, src_id, 0.0, 20.0, 20.0, "Текст клипа", "Мой клип", "Описание клипа",
             "[]", "approved", db.now(), db.now()),
        )

    result = pipeline.export_candidate(cid)
    expected_dir = export_root.resolve() / f"c{cid:03d}_{pipeline.media.safe_slug('Мой клип')}"
    assert expected_dir.name == f"c{cid:03d}_moy-klip"
    assert Path(result["export_dir"]) == expected_dir
    assert (expected_dir / "short.mp4").read_bytes() == b"rendered-mp4"
    assert (expected_dir / "title.txt").read_text(encoding="utf-8").strip() == "Мой клип"
    assert result["url"] == f"/media/exports/{cid}"

    with db.db() as conn:
        stored = conn.execute("SELECT export_path, status FROM candidates WHERE id=?", (cid,)).fetchone()
    assert stored["status"] == "exported"
    assert Path(stored["export_path"]).is_absolute() and Path(stored["export_path"]) == expected_dir

    ov = server.overview()
    cand = next(c for c in ov["candidates"] if c["id"] == cid)
    assert Path(cand["export_abs"]) == expected_dir / "short.mp4"
    assert cand["export_web"] == f"/media/exports/{cid}"
    assert Path(ov["config"]["export_dir"]) == export_root.resolve()
    resp = server.api_export_file(cid)
    assert Path(resp.path) == expected_dir / "short.mp4"

    archive = pipeline.save_project(src_id)
    with zipfile.ZipFile(archive["path"]) as zf:
        names = set(zf.namelist())
    assert f"clips/{expected_dir.name}/short.mp4" in names
    assert f"clips/{expected_dir.name}/title.txt" in names
    assert f"clips/{expected_dir.name}/description.txt" in names

    # Удаление проекта убирает и внешнюю папку экспорта этого клипа.
    assert pipeline.delete_source(src_id)["deleted_candidates"] == 1
    assert not expected_dir.exists()


def test_gpu_vendor_detection_and_recommendation(monkeypatch):
    from app import gpu

    assert gpu.vendor_of("NVIDIA GeForce RTX 3050") == "nvidia"
    assert gpu.vendor_of("AMD Radeon RX 6700 XT") == "amd"
    assert gpu.vendor_of("Intel(R) UHD Graphics 630") == "intel"
    assert gpu.vendor_of("Microsoft Basic Display Adapter") == "none"
    assert gpu.recommended_device("nvidia") == "cuda"
    assert gpu.recommended_device("amd") == "directml"
    assert gpu.recommended_device("intel") == "cpu"
    assert gpu.recommended_device("none") == "cpu"

    # iGPU Intel + дискретная AMD → выбирается AMD (DirectML).
    monkeypatch.setattr(gpu, "_gpu_names", lambda: ["Intel(R) UHD Graphics 630", "AMD Radeon RX 6700 XT"])
    info = gpu.detect(refresh=True)
    assert info["vendor"] == "amd" and info["name"] == "AMD Radeon RX 6700 XT"
    assert info["has_amd"] and not info["has_nvidia"]
    assert info["recommended_device"] == "directml"
    assert "RX 6700" in gpu.label(info)

    # NVIDIA + AMD → приоритет NVIDIA (CUDA).
    monkeypatch.setattr(gpu, "_gpu_names", lambda: ["AMD Radeon(TM) Graphics", "NVIDIA GeForce RTX 4060"])
    info = gpu.detect(refresh=True)
    assert info["vendor"] == "nvidia" and info["recommended_device"] == "cuda"

    # Только служебный адаптер → CPU.
    monkeypatch.setattr(gpu, "_gpu_names", lambda: ["Microsoft Basic Render Driver"])
    info = gpu.detect(refresh=True)
    assert info["vendor"] == "none" and info["gpus"] == [] and info["recommended_device"] == "cpu"

    gpu.detect(refresh=True)  # сброс кеша на реальные значения после теста


def test_downloader_extract_url_and_download_flow(monkeypatch):
    import sys
    import types

    from app import downloader, jobs, pipeline

    assert downloader.extract_url("https://youtu.be/abc123") == "https://youtu.be/abc123"
    assert downloader.extract_url("# comment\nhttps://www.youtube.com/watch?v=x).") == "https://www.youtube.com/watch?v=x"
    assert downloader.is_url("смотри: https://youtu.be/abc") is True
    assert downloader.is_url("C:\\videos\\a.mp4") is False
    with pytest.raises(ValueError):
        downloader.normalize_url("ftp://example.com/a.mp4")

    created: list[Path] = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            config.INBOX_DIR.mkdir(parents=True, exist_ok=True)
            p = config.INBOX_DIR / "Тестовое видео [abc].mp4"
            p.write_bytes(b"x" * 2048)
            created.append(p)
            return {"title": "Тестовое видео", "id": "abc", "requested_downloads": [{"filepath": str(p)}]}

        def prepare_filename(self, info):
            return str(config.INBOX_DIR / "Тестовое видео [abc].mp4")

    monkeypatch.setattr(downloader, "_resolve_ips", lambda host: ["93.184.216.34"])
    opts = downloader._ydl_options(config.INBOX_DIR, None)
    assert opts["max_filesize"] == config.MAX_DOWNLOAD_BYTES and opts["format"]
    # защита от SSRF: приватные, loopback и link-local адреса запрещены
    monkeypatch.setattr(downloader, "_resolve_ips", lambda host: ["127.0.0.1"])
    with pytest.raises(ValueError):
        downloader.ensure_public_url("http://example.com/x")
    for ip in ("192.168.1.10", "10.0.0.5", "169.254.169.254", "172.16.0.1"):
        monkeypatch.setattr(downloader, "_resolve_ips", lambda host, _ip=ip: [_ip])
        with pytest.raises(ValueError):
            downloader.ensure_public_url(f"http://example.com/{ip}")
    monkeypatch.setattr(downloader, "_resolve_ips", lambda host: ["93.184.216.34"])
    for bad in ("http://localhost:8000/api/overview", "http://printer.local/x", "file:///C:/a.mp4"):
        with pytest.raises(ValueError):
            downloader.ensure_public_url(bad)
    assert downloader.ensure_public_url("https://youtu.be/abc") == "https://youtu.be/abc"

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    calls = []

    def fake_add_source(path, filename=None, clip_mode="auto", clip_limit=None):
        calls.append((Path(path), filename, clip_mode, clip_limit))
        return 77

    monkeypatch.setattr(pipeline, "add_source", fake_add_source)
    monkeypatch.setattr(jobs, "enqueue_analyze", lambda sid: calls.append(("analyze", sid)) or 88)
    res = downloader.download_and_add("https://youtu.be/abc", clip_mode="count", clip_limit=3)
    assert res["source_id"] == 77 and res["job_id"] == 88 and res["title"] == "Тестовое видео"
    assert calls[0][0] == created[0] and calls[0][2] == "count" and calls[0][3] == 3
    assert ("analyze", 77) in calls


def test_api_sources_url_enqueues_download(monkeypatch):
    from app import jobs, server

    enq = []
    monkeypatch.setattr(jobs, "enqueue_download",
                        lambda url, clip_mode="auto", clip_limit=None: enq.append((url, clip_mode, clip_limit)) or 901)
    monkeypatch.setattr(jobs, "active_jobs", lambda: [])
    out = server.api_add_source_url(server.SourcePathIn(path="  https://youtu.be/abc123  ", clip_mode="auto"))
    assert out == {"job_id": 901, "url": "https://youtu.be/abc123", "clip_mode": "auto", "clip_limit": None}
    assert enq == [("https://youtu.be/abc123", "auto", None)]
    with pytest.raises(server.HTTPException) as ei:
        server.api_add_source_url(server.SourcePathIn(path="C:\\video.mp4"))
    assert ei.value.status_code == 400
    monkeypatch.setattr(jobs, "active_jobs", lambda: [{"kind": "download"}])
    with pytest.raises(server.HTTPException) as ei2:
        server.api_add_source_url(server.SourcePathIn(path="https://youtu.be/abc"))
    assert ei2.value.status_code == 409


def test_app_version_exposed(fresh_db):
    from app import server, version

    assert version.APP_VERSION == "0.2.2" and version.APP_BUILD
    ov = server.overview()
    cfg = ov["config"]
    assert cfg["app_name"] == "Shorts Cutter"
    assert cfg["app_version"] == version.APP_VERSION and cfg["app_build"] == version.APP_BUILD
    assert version.APP_VERSION in cfg["app_version_string"]


def test_server_guard_upload_and_headers(fresh_db, monkeypatch):
    import io

    from fastapi.testclient import TestClient
    from starlette.datastructures import UploadFile as StarletteUploadFile

    from app import server, ytdlp_update

    monkeypatch.setattr(ytdlp_update, "start_background_check", lambda *a, **k: None)
    with TestClient(server.app, base_url="http://127.0.0.1:8000") as client:
        r = client.get("/api/overview")
        assert r.status_code == 200 and r.headers.get("x-content-type-options") == "nosniff"
        # DNS rebinding / чужой Host
        assert client.get("/api/overview", headers={"host": "evil.example:8000"}).status_code == 403
        # CSRF: чужой Origin и межсайтовый запрос
        assert client.post("/api/ranker/train", headers={"origin": "http://evil.example"}).status_code == 403
        assert client.post("/api/ranker/train", headers={"sec-fetch-site": "cross-site"}).status_code == 403
        # Без сессионного токена API закрыт (кроме overview)
        assert client.post("/api/ranker/train").status_code == 403
        assert client.get("/api/settings").status_code == 403
        # Главная выдаёт HttpOnly-cookie с токеном и security-заголовки
        home = client.get("/")
        assert home.status_code == 200
        set_cookie = home.headers.get("set-cookie", "").lower()
        assert "sc_token" in set_cookie and "httponly" in set_cookie
        assert "content-security-policy" in home.headers and "frame-ancestors 'none'" in home.headers["content-security-policy"]
        assert home.headers.get("x-frame-options") == "DENY"
        # Старый публичный mount /data закрыт
        assert client.get("/data/shorts.db").status_code == 404
        # Запрос с cookie или заголовком токена проходит
        assert client.get("/api/settings").status_code == 200
        assert client.get("/api/settings", headers={"x-session-token": server.SESSION_TOKEN}).status_code == 200
        r_yt = client.get("/api/ytdlp")
        assert r_yt.status_code == 200 and r_yt.json()["current"]
        # Свой Origin проходит, но /api/deps/install без тела отклоняется
        r5 = client.post("/api/deps/install", headers={"origin": "http://127.0.0.1:8000"})
        assert r5.status_code in (400, 422)

    # Импорт по пути: только видеофайлы; служебные файлы data/ закрыты
    with pytest.raises(server.HTTPException) as ei_path:
        server._validate_source_path(str(config.DB_PATH))
    assert ei_path.value.status_code == 400
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as fh:
        fh.write(b"<html>x</html>")
        html_path = Path(fh.name)
    try:
        with pytest.raises(server.HTTPException) as ei_ext:
            server._validate_source_path(str(html_path))
        assert ei_ext.value.status_code == 400
    finally:
        html_path.unlink(missing_ok=True)

    # не-видео файлы не принимаются
    up = StarletteUploadFile(filename="evil.html", file=io.BytesIO(b"<html>x</html>"))
    with pytest.raises(server.HTTPException) as ei:
        server.api_upload_source(file=up, clip_mode="auto", clip_limit=None)
    assert ei.value.status_code == 400 and not list(config.INBOX_DIR.glob("upload_*.html"))
    # лимит размера
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1024 * 1024)
    big = StarletteUploadFile(filename="clip.mp4", file=io.BytesIO(b"0" * (1024 * 1024 + 10)))
    with pytest.raises(server.HTTPException) as ei2:
        server.api_upload_source(file=big, clip_mode="auto", clip_limit=None)
    assert ei2.value.status_code == 413 and not list(config.INBOX_DIR.glob("upload_*.mp4"))


def test_portable_frozen_engine_install(monkeypatch, tmp_path):
    import sys

    from app import deps, engines, whisper_onnx

    assert config.is_frozen() is False
    monkeypatch.setattr(config, "is_frozen", lambda: True)
    monkeypatch.setattr(config, "ENGINES_DIR", tmp_path / "engines")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(config, "WHISPER_DEVICE", "directml")
    monkeypatch.setattr(config, "WHISPER_MODEL", "base")
    engines.reset_cache()

    events: list[tuple] = []

    def fake_pip_to(target, packages, progress=None, label=""):
        events.append((Path(target), tuple(packages), label))
        (target / "onnxruntime" / "capi").mkdir(parents=True, exist_ok=True)
        (target / "onnxruntime" / "capi" / "onnxruntime_providers_shared.dll").write_bytes(b"dll")

    def fake_download(model, progress=None, sources=("modelscope", "huggingface", "hf-mirror")):
        events.append(("model", model))
        t = whisper_onnx.local_model_dir(model)
        (t / "onnx").mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "tokenizer.json", "onnx/encoder_model_int8.onnx",
                     "onnx/decoder_model_merged_int8.onnx"):
            (t / name).write_bytes(b"x")
        return t

    monkeypatch.setattr(deps, "_pip_install_to", fake_pip_to)
    monkeypatch.setattr(deps, "reset_runtime_cache", lambda: None)
    monkeypatch.setattr(whisper_onnx, "download_model", fake_download)

    assert deps._whisper_package_installed("directml") is False
    assert deps._pip_available() is True
    res = deps.install_dependencies(["whisper_directml"])
    assert events[0] == (tmp_path / "engines" / "directml", deps.DIRECTML_PIP_PACKAGES, "onnxruntime-directml")
    assert events[1] == ("model", "base")
    assert engines.marker("directml").is_file() and engines.is_installed("directml")
    assert res["installed"] == ["whisper_directml"]
    assert res["status"]["whisper"]["ok"] is True and res["status"]["engine"] == "directml"
    assert deps._whisper_package_installed("directml") is True
    assert str(tmp_path / "engines" / "directml") in sys.path

    # cuda-движок в frozen-режиме тоже ставится в свою папку
    monkeypatch.setattr(config, "WHISPER_DEVICE", "cuda")
    monkeypatch.setattr(config, "WHISPER_MODEL", "tiny")
    events.clear()
    monkeypatch.setattr(whisper_onnx, "download_model", fake_download)
    res2 = deps.install_dependencies(["whisper_cuda"])
    assert events[0][0] == tmp_path / "engines" / "cuda"
    cuda_names = {spec.split("==", 1)[0] for spec in events[0][1]}
    assert {"nvidia-cublas-cu12", "faster-whisper"} <= cuda_names
    assert engines.is_installed("cuda") and res2["installed"] == ["whisper_cuda"]
    engines.reset_cache()


def test_engine_and_requirements_versions_pinned():
    from app import deps

    for group in (deps.CUDA_PIP_PACKAGES, deps.CPU_PIP_PACKAGES, deps.DIRECTML_PIP_PACKAGES):
        assert all("==" in spec for spec in group), group
    req = [ln.strip() for ln in (config.ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
           if ln.strip() and not ln.strip().startswith("#")]
    assert req and all("==" in ln for ln in req), req


def test_ytdlp_update_installs_into_target_and_switches_import(monkeypatch, tmp_path):
    import importlib
    import sys

    from app import deps, ytdlp_update

    monkeypatch.setattr(config, "ENGINES_DIR", tmp_path / "engines")
    ytdlp_update.reset_state_for_tests()
    assert ytdlp_update.installed_version() is None
    assert ytdlp_update.current_version() == ytdlp_update.BUNDLED_VERSION

    monkeypatch.setattr(ytdlp_update, "fetch_latest", lambda timeout=6.0: "9999.1.1")
    seen: list[tuple] = []

    def fake_pip_to(target, packages, progress=None, label=""):
        seen.append((Path(target), tuple(packages)))
        (Path(target) / "yt_dlp").mkdir(parents=True, exist_ok=True)
        (Path(target) / "yt_dlp" / "__init__.py").write_text(
            "def fake_marker():\n    return 'updated'\n", encoding="utf-8")
        (Path(target) / "yt_dlp" / "version.py").write_text("__version__ = '9999.1.1'\n", encoding="utf-8")

    monkeypatch.setattr(deps, "_pip_install_to", fake_pip_to)
    try:
        st = ytdlp_update.check_update()
        assert st["latest"] == "9999.1.1" and st["update_available"] is True
        res = ytdlp_update.update()
        assert res["updated"] is True and res["loaded"] == "9999.1.1"
        assert seen and seen[0][1] == ("yt-dlp==9999.1.1",)
        assert ytdlp_update.installed_version() == "9999.1.1"
        assert ytdlp_update.current_version() == "9999.1.1"
        mod = ytdlp_update.load_ytdlp()
        assert mod.fake_marker() == "updated"
        assert ytdlp_update.loaded_version() == "9999.1.1"
        assert ytdlp_update.status()["source"] == "updated"
        # повторное обновление до той же версии — no-op
        res2 = ytdlp_update.update()
        assert res2["updated"] is False and len(seen) == 1
        # автообновление больше не ходит в сеть в этом процессе
        st2 = ytdlp_update.auto_update_if_available()
        assert st2["current"] == "9999.1.1"
    finally:
        ytdlp_update.reset_state_for_tests()
        for name in [n for n in sys.modules if n == "yt_dlp" or n.startswith("yt_dlp.")]:
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_ytdlp_update_rejects_bad_version(monkeypatch, tmp_path):
    from app import ytdlp_update

    monkeypatch.setattr(config, "ENGINES_DIR", tmp_path / "engines")
    with pytest.raises(ValueError):
        ytdlp_update._validated_version("1.0; rm -rf /")
