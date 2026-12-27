"""CLI: serve / synth / analyze / demo / train / list."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def cmd_synth(args: argparse.Namespace) -> int:
    from . import synthetic
    meta = synthetic.generate_synthetic(args.out)
    print("Синтетический источник создан:")
    print("  файл:", meta["path"])
    print("  длительность: %.1f с" % meta["duration"])
    for s in meta["segments"]:
        print(f"  {s['start']:6.1f}–{s['end']:6.1f}  {s['label']}")
    return 0


def _print_progress(message: str, percent: float | None = None) -> None:
    prefix = f"{percent:5.1f}% " if percent is not None else ""
    print(f"  {prefix}{message}", flush=True)


def _analyze_path(video: str, clip_mode: str | None = None, clip_limit: int | None = None) -> int:
    from . import config, db, pipeline
    config.ensure_dirs()
    db.init_db()
    mode_norm: str | None = None
    limit_norm: int | None = None
    if clip_mode is not None:
        try:
            mode_norm, limit_norm = pipeline.normalize_clip_options(clip_mode, clip_limit)
        except ValueError as exc:
            print("Ошибка:", exc)
            return 2
    try:
        source_id = pipeline.add_source(video, clip_mode=mode_norm or "auto", clip_limit=limit_norm)
    except ValueError as exc:
        import re
        m = re.search(r"#(\d+)", str(exc))
        if not m:
            print("Ошибка:", exc)
            return 2
        source_id = int(m.group(1))
        if mode_norm is not None:
            pipeline.set_clip_options(source_id, mode_norm, limit_norm)
        print(f"Видео уже добавлено как источник #{source_id} — повторяю анализ.")
    except FileNotFoundError as exc:
        print("Ошибка:", exc)
        return 2
    print(f"Источник #{source_id}: {Path(video).name}")
    result = pipeline.process_source(source_id, _print_progress)
    print("Готово:", json.dumps(result, ensure_ascii=False))
    _print_candidates(source_id)
    return 0


def _print_candidates(source_id: int | None = None) -> None:
    from . import db
    with db.db() as conn:
        if source_id is None:
            rows = conn.execute("SELECT * FROM candidates ORDER BY score DESC").fetchall()
        else:
            rows = conn.execute("SELECT * FROM candidates WHERE source_id=? ORDER BY score DESC", (source_id,)).fetchall()
    if not rows:
        print("Кандидатов нет.")
        return
    print(f"{'ID':>4} {'Скор':>5} {'Начало':>7} {'Конец':>6} {'Длит':>5}  Заголовок")
    for r in rows:
        print(f"{r['id']:>4} {r['score']:>5.1f} {r['start']:>7.1f} {r['end']:>6.1f} {r['duration']:>5.1f}  {r['title']}")
        reasons = db.loads(r["reasons"], [])
        for reason in reasons[:2]:
            print(" " * 9 + "• " + reason)


def cmd_analyze(args: argparse.Namespace) -> int:
    from . import config
    if args.language:
        config.WHISPER_LANGUAGE = args.language
    if args.model:
        config.WHISPER_MODEL = args.model
    if args.device:
        config.WHISPER_DEVICE = args.device
    clip_mode = "full" if args.full else ("count" if args.clips is not None else None)
    return _analyze_path(args.video, clip_mode=clip_mode, clip_limit=args.clips)


def cmd_demo(args: argparse.Namespace) -> int:
    from . import config, db, synthetic, pipeline
    config.ensure_dirs()
    db.init_db()
    if args.language:
        config.WHISPER_LANGUAGE = args.language
    if args.model:
        config.WHISPER_MODEL = args.model
    print("1/2 Генерирую синтетический источник…", flush=True)
    meta = synthetic.generate_synthetic()
    print("  " + meta["path"])
    clip_mode = "full" if args.full else ("count" if args.clips is not None else "auto")
    clip_limit = args.clips if clip_mode == "count" else None
    try:
        source_id = pipeline.add_source(meta["path"], clip_mode=clip_mode, clip_limit=clip_limit)
    except ValueError as exc:
        print("Ошибка:", exc)
        return 2
    print(f"2/2 Анализирую источник #{source_id}…", flush=True)
    result = pipeline.process_source(source_id, _print_progress)
    print("Готово:", json.dumps(result, ensure_ascii=False))
    _print_candidates(source_id)
    return 0


def cmd_fetch_model(args: argparse.Namespace) -> int:
    from . import config, transcribe
    config.ensure_dirs()
    name = args.model or config.WHISPER_MODEL
    state = {"last": -1}

    def progress(done: int, total: int) -> None:
        if total <= 0:
            return
        pct = int(100 * done / total)
        if pct >= state["last"] + 2 or pct >= 100:
            state["last"] = pct
            print(f"\r  {name}: {pct:3d}% ({done / 1048576:.1f} / {total / 1048576:.1f} МБ)", end="", flush=True)

    print(f"Скачиваю модель faster-whisper «{name}» с зеркала {args.source}…")
    try:
        target = transcribe.download_model(name, source=args.source, progress=progress)
    except Exception as exc:  # noqa: BLE001
        print("\nОшибка:", exc)
        return 2
    print(f"\nГотово: {target}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from . import config, db, ranker
    config.ensure_dirs()
    db.init_db()
    try:
        meta = ranker.train_ranker()
    except RuntimeError as exc:
        print("Ошибка:", exc)
        return 2
    print("Ранкер обучен:")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    from . import config, db
    config.ensure_dirs()
    db.init_db()
    with db.db() as conn:
        srcs = conn.execute("SELECT * FROM sources ORDER BY id").fetchall()
    print("Источники:")
    for s in srcs:
        print(f"  #{s['id']} [{s['status']}] {s['filename']} — {s['duration'] or 0:.1f} с, {s['width']}×{s['height']}, backend={s['backend']}")
        if s["error"]:
            print("     ошибка:", s["error"][:200])
    _print_candidates()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from . import config, db
    config.ensure_dirs()
    db.init_db()
    url = f"http://{args.host}:{args.port}"
    print(f"Shorts Cutter: {url}")
    print(f"Данные: {config.DATA_DIR}")
    if args.open:
        threading.Timer(2.6, lambda: webbrowser.open(url)).start()
    uvicorn.run("app.server:app", host=args.host, port=args.port, reload=False, log_level="info")
    return 0


def cmd_desktop(args: argparse.Namespace) -> int:
    from . import desktop
    return desktop.run_desktop(debug=bool(args.debug))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shorts-cutter", description="Автонарезка Shorts + оценка виральности + ручной ревью.")
    from . import config as _config

    p.add_argument("--version", action="version", version=f"{_config.APP_NAME} {_config.version_string()}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("desktop", help="открыть приложение в нативном окне (pywebview + WebView2)")
    s.add_argument("--debug", action="store_true", help="подробные логи и инструменты разработчика WebView2")
    s.set_defaults(func=cmd_desktop)

    s = sub.add_parser("serve", help="запустить веб-интерфейс ревью в браузере")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--open", action="store_true", help="открыть браузер")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("synth", help="сгенерировать синтетический тестовый источник (TTS)")
    s.add_argument("--out", default=None, help="имя файла в data/inbox")
    s.set_defaults(func=cmd_synth)

    def add_clip_args(parser: argparse.ArgumentParser) -> None:
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--clips", type=int, default=None,
                           help="режим «заданное количество»: сколько клипов нарезать (1–100 по умолчанию)")
        group.add_argument("--full", action="store_true",
                           help="режим «всё видео»: последовательные клипы без пропусков на весь хронометраж")

    s = sub.add_parser("analyze", help="проанализировать видеофайл (синхронно)")
    s.add_argument("video")
    s.add_argument("--language", default=None, help="ru / en / auto")
    s.add_argument("--model", default=None, help="tiny / base / small / medium / large-v3")
    s.add_argument("--device", default=None, help="auto / cuda / cpu")
    add_clip_args(s)
    s.set_defaults(func=cmd_analyze)

    s = sub.add_parser("demo", help="синтетический источник + полный анализ")
    s.add_argument("--language", default=None)
    s.add_argument("--model", default=None)
    add_clip_args(s)
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("fetch-model", help="скачать модель faster-whisper в data/models/whisper (по умолчанию с зеркала ModelScope)")
    s.add_argument("--model", default=None, help="tiny / base / small / medium / large-v3 (по умолчанию WHISPER_MODEL)")
    s.add_argument("--source", default="modelscope", choices=["modelscope", "huggingface"])
    s.set_defaults(func=cmd_fetch_model)

    s = sub.add_parser("train", help="обучить ранкер на внесённой статистике")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("list", help="показать источники и кандидатов")
    s.set_defaults(func=cmd_list)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
