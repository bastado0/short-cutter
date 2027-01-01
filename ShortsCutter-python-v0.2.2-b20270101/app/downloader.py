"""Скачивание видео по ссылке (YouTube и тысячи других сайтов) через yt-dlp.

Используется, когда пользователь перетаскивает ссылку в окно программы или вставляет её
в поле пути. Файл сохраняется в data/inbox, затем регистрируется как источник и ставится в анализ.
"""
from __future__ import annotations

import ipaddress
import re
import socket
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from . import config

ProgressCb = Callable[[str, float | None], None]
_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_TRAILING = ".,;:!?)]}>'\"»…"


def extract_url(text: Any) -> str:
    """Возвращает первую http(s)-ссылку из текста (или пустую строку)."""
    raw = str(text or "")
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):  # text/uri-list: строки-комментарии
            continue
        m = _URL_RE.search(line)
        if m:
            return m.group(0).rstrip(_TRAILING)
    return ""


def is_url(text: Any) -> bool:
    return bool(extract_url(text))


def normalize_url(url: str) -> str:
    found = extract_url(url)
    if not found:
        raise ValueError("Некорректная ссылка: нужен адрес, начинающийся с http:// или https://")
    parsed = urllib.parse.urlparse(found)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("Некорректная ссылка: нужен адрес, начинающийся с http:// или https://")
    return found


def _resolve_ips(host: str) -> list[str]:
    """Резолвит имя хоста в IP-адреса (отдельная функция — для тестов)."""
    infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    out: list[str] = []
    for info in infos:
        ip = str(info[4][0]).split("%", 1)[0]
        if ip not in out:
            out.append(ip)
    return out


def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    return not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast
                or addr.is_reserved or addr.is_unspecified)


def ensure_public_url(url: str) -> str:
    """Проверяет, что ссылка ведёт на публичный http(s)-адрес (защита от SSRF во внутреннюю сеть)."""
    found = normalize_url(url)
    host = (urllib.parse.urlparse(found).hostname or "").strip().lower()
    if not host or host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        raise ValueError("Ссылки на локальные адреса и имена хостов запрещены.")
    try:
        ips = _resolve_ips(host)
    except OSError as exc:
        raise RuntimeError(f"Не удалось разрешить адрес «{host}»: {exc}") from exc
    if not ips:
        raise RuntimeError(f"Не удалось разрешить адрес «{host}».")
    for ip in ips:
        if not _is_public_ip(ip):
            raise ValueError("Ссылка ведёт на локальный или служебный адрес — скачивание запрещено.")
    return found


def _ffmpeg_dir() -> str | None:
    try:
        return str(Path(config.ffmpeg_path()).parent)
    except Exception:  # noqa: BLE001
        return None


def _ydl_options(out_dir: Path, progress: ProgressCb | None) -> dict[str, Any]:
    state: dict[str, Any] = {"title": "", "last_pct": -1}

    def on_download(d: dict[str, Any]) -> None:
        if not progress:
            return
        info = d.get("info_dict") or {}
        title = str(info.get("title") or state["title"] or "").strip()
        state["title"] = title
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            if done > config.MAX_DOWNLOAD_BYTES:
                raise RuntimeError(
                    f"видео превышает лимит {config.MAX_DOWNLOAD_BYTES // (1024 * 1024)} МБ"
                )
            pct = (100.0 * done / total) if total else None
            if pct is not None:
                pct = round(min(90.0, pct * 0.9), 1)
                if abs(pct - state["last_pct"]) < 0.7:
                    return
                state["last_pct"] = pct
            msg = f"скачиваю «{title[:60]}»" if title else "скачиваю видео"
            progress(msg, pct)

    def on_post(d: dict[str, Any]) -> None:
        if progress and d.get("status") == "started":
            progress("обрабатываю видео (звук/формат)…", 93.0)

    opts: dict[str, Any] = {
        "outtmpl": {"default": str(out_dir / "%(title).100B [%(id)s].%(ext)s")},
        "noplaylist": True,
        "playlist_items": "1",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "windowsfilenames": True,
        "trim_file_name": 150,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 25,
        "max_filesize": int(config.MAX_DOWNLOAD_BYTES),
        "progress_hooks": [on_download],
        "postprocessor_hooks": [on_post],
    }
    ff_dir = _ffmpeg_dir()
    if ff_dir:
        opts["ffmpeg_location"] = ff_dir
        opts["format"] = "bv*[ext=mp4]+ba[ext=m4a]/bv*+ba/b[ext=mp4]/b"
        opts["merge_output_format"] = "mp4"
    else:
        opts["format"] = "b[ext=mp4]/b"
    return opts


def _final_path(info: dict[str, Any], ydl: Any) -> Path:
    requested = info.get("requested_downloads") or []
    candidates: list[Path] = []
    if requested and requested[0].get("filepath"):
        candidates.append(Path(requested[0]["filepath"]))
    try:
        candidates.append(Path(ydl.prepare_filename(info)))
    except Exception:  # noqa: BLE001
        pass
    for c in candidates:
        if c.exists():
            return c
    for c in candidates:
        alt = c.with_suffix(".mp4")
        if alt.exists():
            return alt
    raise RuntimeError("Видео скачано, но итоговый файл не найден на диске.")


def download_video(url: str, progress: ProgressCb | None = None) -> dict[str, Any]:
    """Скачивает видео в data/inbox. Возвращает {'path', 'title', 'url'}."""
    url = ensure_public_url(url)
    from . import ytdlp_update
    try:
        yt_dlp = ytdlp_update.load_ytdlp()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Не установлен пакет yt-dlp — без него скачивание по ссылке недоступно. "
            "Установите его: pip install yt-dlp"
        ) from exc
    config.ensure_dirs()
    out_dir = config.INBOX_DIR
    if progress:
        progress("получаю информацию о видео…", 0.0)
    opts = _ydl_options(out_dir, progress)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if not isinstance(info, dict):
                raise RuntimeError("Сайт не вернул информацию о видео.")
            path = _final_path(info, ydl)
    except Exception as exc:  # noqa: BLE001
        text = str(exc).replace("ERROR: ", "").strip()
        raise RuntimeError(f"Не удалось скачать видео по ссылке: {text[:600]}") from exc
    title = str(info.get("title") or path.stem).strip() or path.stem
    return {"path": path, "title": title, "url": url}


def download_and_add(url: str, clip_mode: str = "auto", clip_limit: Any = None,
                     progress: ProgressCb | None = None) -> dict[str, Any]:
    """Скачивает видео, добавляет источник и ставит анализ в очередь. Вызывается из jobs."""
    from . import jobs, pipeline

    got = download_video(url, progress=progress)
    path: Path = got["path"]
    if progress:
        progress("регистрирую источник…", 96.0)
    try:
        source_id = pipeline.add_source(
            path, filename=f"{got['title'][:120]}{path.suffix}",
            clip_mode=clip_mode, clip_limit=clip_limit,
        )
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    job_id = jobs.enqueue_analyze(source_id)
    if progress:
        progress("видео скачано, анализ поставлен в очередь", 100.0)
    return {
        "source_id": source_id,
        "job_id": job_id,
        "title": got["title"],
        "filename": path.name,
        "url": got["url"],
        "clip_mode": clip_mode,
        "clip_limit": clip_limit,
    }
