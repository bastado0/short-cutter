"""Вертикальный рендер 9:16: blur-pad, активный кроп по лицу, субтитры."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable

from . import config, media, subtitles

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ProgressCb = Callable[[float, str], None] | None

HAAR_CASCADE = "haarcascade_frontalface_default.xml"


def _noop_progress(percent: float, message: str) -> None:  # pragma: no cover
    pass


# ---------------------------------------------------------------------------
# Поиск лица и траектория кропа
# ---------------------------------------------------------------------------
def _face_cascade():
    import cv2
    path = Path(cv2.data.haarcascades) / HAAR_CASCADE
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        return None
    return cascade


def detect_face_track(source_path: str | Path, clip_start: float, clip_end: float,
                      src_fps: float, sample_fps: float = 4.0) -> dict[str, Any]:
    """Ищет лица на протяжении фрагмента. Возвращает нормализованные X-координаты центров."""
    try:
        import cv2
    except Exception:
        return {"samples": 0, "points": [], "src_w": 0}
    cascade = _face_cascade()
    if cascade is None:
        return {"samples": 0, "points": [], "src_w": 0}
    cap = cv2.VideoCapture(str(source_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        return {"samples": 0, "points": [], "src_w": 0}
    src_fps = src_fps or config.FPS
    duration = max(0.1, clip_end - clip_start)
    start_frame = max(0, int(round(clip_start * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    step = max(1, int(round(src_fps / sample_fps)))
    n_frames = int(duration * src_fps) + 1
    samples = 0
    points: list[dict[str, float]] = []
    src_w = 0
    prev_cx: float | None = None
    try:
        for n in range(n_frames + 1):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if n % step != 0:
                continue
            samples += 1
            h, w = frame.shape[:2]
            src_w = w
            scale = min(1.0, 480.0 / float(w))
            small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            min_side = max(24, int(36 * scale))
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                             minSize=(min_side, min_side))
            if len(faces) == 0:
                continue
            sh, sw = gray.shape[:2]
            best = None
            best_score = -1.0
            for (x, y, fw, fh) in faces:
                cx = (x + fw / 2.0) / sw
                area = (fw * fh) / float(sw * sh)
                score = area
                if prev_cx is not None:
                    score *= 1.0 / (1.0 + 2.0 * abs(cx - prev_cx))  # предпочитаем то же лицо
                if score > best_score:
                    best_score = score
                    best = cx
            if best is not None:
                prev_cx = best
                points.append({"t": round(n / src_fps, 3), "cx": round(float(best), 4)})
    finally:
        cap.release()
    return {"samples": samples, "points": points, "src_w": src_w}


def crop_trajectory(points: list[dict[str, float]], src_w: int, crop_w: int,
                    duration: float, fps: float) -> Any:
    """Сглаженная траектория X-кропа (в пикселях исходника) для каждого выходного кадра."""
    import numpy as np

    max_x = max(0.0, src_w - crop_w)
    n_out = max(1, int(round(duration * fps)))
    if not points or src_w <= 0:
        return np.full(n_out, max_x / 2.0, dtype="float32")
    pts = sorted(points, key=lambda p: p["t"])
    pt_t = np.array([p["t"] for p in pts], dtype="float64")
    pt_x = np.array([max(0.0, min(max_x, p["cx"] * src_w - crop_w / 2.0)) for p in pts], dtype="float64")

    # сетка 10 Гц: интерполяция + экспоненциальное сглаживание
    step = 0.1
    grid = np.arange(0.0, duration + step, step)
    raw = np.interp(grid, pt_t, pt_x, left=pt_x[0], right=pt_x[-1])
    smooth = np.empty_like(raw)
    smooth[0] = raw[0]
    alpha = 0.16
    max_speed = 220.0  # px/сек в координатах исходника
    prev = smooth[0]
    for i in range(1, len(raw)):
        target = prev + alpha * (raw[i] - prev)
        delta = target - prev
        limit = max_speed * step
        target = prev + max(-limit, min(limit, delta))
        smooth[i] = target
        prev = target
    t_out = np.arange(n_out, dtype="float64") / fps
    x_out = np.interp(t_out, grid, smooth)
    x_out = np.clip(x_out, 0.0, max_x)
    return x_out.astype("float32")


# ---------------------------------------------------------------------------
# Рендер
# ---------------------------------------------------------------------------
def _ffmpeg_cmd() -> str:
    return config.ffmpeg_path()


def _thread_args() -> list[str]:
    threads = config.performance_ffmpeg_threads()
    return ["-threads", str(threads)] if threads else []


def _run_ffmpeg(args: list[str], cwd: Path | None = None) -> None:
    full_args = list(args)
    thread_args = _thread_args()
    if thread_args and full_args:
        full_args = full_args[:-1] + thread_args + full_args[-1:]
    proc = subprocess.run(
        [_ffmpeg_cmd(), "-hide_banner", "-loglevel", "error", "-y"] + full_args,
        cwd=str(cwd) if cwd else None,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=config.process_creationflags(),
    )
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg: " + (proc.stderr or proc.stdout or "").strip()[-1400:])


def _encode_args(width: int, height: int, fps: int, crf: float, preset: str) -> list[str]:
    return [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", str(fps),
        "-c:a", "aac", "-b:a", "160k", "-map_metadata", "-1", "-movflags", "+faststart",
    ]


def _blur_filter(width: int, height: int, subs_name: str | None) -> str:
    # Фон размываем в уменьшенном масштабе (в 4 раза меньше по сторонам) и растягиваем обратно:
    # визуально то же самое, а по пикселям в ~16 раз дешевле — экспорт 1080×1920 идёт заметно быстрее.
    bw = max(48, (width // 4) // 2 * 2)
    bh = max(48, (height // 4) // 2 * 2)
    radius = max(4, min(14, int(round(min(bw, bh) / 30))))
    chain = (
        f"[0:v]split=2[bg][fg];"
        f"[bg]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},"
        f"boxblur={radius}:2,scale={width}:{height}:flags=bicubic[bg2];"
        f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease[fg2];"
        f"[bg2][fg2]overlay=(W-w)/2:(H-h)/2:shortest=1[v0]"
    )
    if subs_name:
        chain += f";[v0]subtitles={subs_name}[v]"
        out_label = "[v]"
    else:
        out_label = "[v0]"
    return chain


def _fit_filter(width: int, height: int, subs_name: str | None) -> str:
    chain = (
        f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black[v0]"
    )
    if subs_name:
        chain += f";[v0]subtitles={subs_name}[v]"
        return chain
    return chain


def _render_simple(source: Path, start: float, dur: float, out: Path, width: int, height: int,
                   fps: int, subs_name: str | None, cwd: Path, mode: str, crf: float, preset: str) -> None:
    filt = _fit_filter(width, height, subs_name) if mode == "fit" else _blur_filter(width, height, subs_name)
    out_label = "[v]" if subs_name else "[v0]"
    args = [
        "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(source),
        "-filter_complex", filt, "-map", out_label, "-map", "0:a:0?",
        "-t", f"{dur:.3f}", "-shortest",
    ] + _encode_args(width, height, fps, crf, preset) + [str(out)]
    _run_ffmpeg(args, cwd=cwd)


def _render_crop(source: Path, start: float, clip_end: float, out: Path, width: int, height: int,
                 fps: int, subs_name: str | None, cwd: Path, src_info: dict[str, Any],
                 track: dict[str, Any], crf: float, preset: str, progress_cb: Callable[[float, str], None]) -> None:
    import cv2

    sw, sh = int(src_info["width"]), int(src_info["height"])
    src_fps = float(src_info.get("fps") or config.FPS)
    dur = clip_end - start
    crop_w = int(round(sh * width / height / 2.0) * 2)
    crop_w = max(2, min(sw, crop_w))
    crop_x = crop_trajectory(track["points"], sw, crop_w, dur, fps)
    n_out = max(1, int(round(dur * fps)))
    if len(crop_x) < n_out:
        crop_x = list(crop_x) + [float(crop_x[-1])] * (n_out - len(crop_x))

    interim = cwd / "interim.mp4"
    log_path = cwd / "crop_ffmpeg.log"
    cmd = [
        _ffmpeg_cmd(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-r", str(fps),
        "-c:a", "aac", "-b:a", "160k", "-t", f"{dur:.3f}", "-shortest", "-movflags", "+faststart",
    ] + _thread_args() + [str(interim)]
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError("OpenCV не смог открыть исходное видео")
    start_frame = max(0, int(round(start * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    log_file = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_file,
                            creationflags=config.process_creationflags())
    written = 0
    read_idx = 0
    last_frame = None
    try:
        for k in range(n_out):
            target_idx = int(round(k * src_fps / fps))
            frame = last_frame
            while read_idx <= target_idx:
                ok, frm = cap.read()
                if not ok or frm is None:
                    frame = None
                    break
                frame = frm
                last_frame = frm
                read_idx += 1
            if frame is None:
                break
            if frame.shape[1] != sw or frame.shape[0] != sh:
                frame = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
            x = int(round(float(crop_x[k])))
            x = max(0, min(sw - crop_w, x))
            cropped = frame[:, x:x + crop_w]
            resized = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
            try:
                proc.stdin.write(resized.tobytes())
            except (BrokenPipeError, OSError):
                break
            written += 1
            if written % 30 == 0:
                progress_cb(10.0 + 70.0 * k / max(1, n_out), f"кроп {k}/{n_out} кадров")
    finally:
        cap.release()
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        code = proc.wait()
        log_file.close()
    if code != 0 or written == 0 or not interim.exists():
        log = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path.exists() else ""
        raise RuntimeError(f"ffmpeg (crop) завершился с кодом {code}, записано кадров: {written}. {log}")

    if subs_name:
        progress_cb(82.0, "прожигаю субтитры")
        _run_ffmpeg([
            "-i", "interim.mp4", "-vf", f"subtitles={subs_name}",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", "-map_metadata", "-1", str(out),
        ], cwd=cwd)
    else:
        shutil.move(str(interim), str(out))


def render_clip(source_path: str | Path, start: float, end: float, out_path: str | Path,
                width: int, height: int, words: list[dict[str, Any]] | None = None,
                title: str = "", subs: bool = True, mode: str = "auto", fps: int | None = None,
                crf: float = 20, preset: str = "veryfast",
                progress_cb: ProgressCb = None,
                cues: list[dict[str, Any]] | None = None) -> str:
    """Рендерит фрагмент [start, end] в вертикальное видео. Возвращает использованный режим.

    cues=None — автосубтитры из слов; cues=[...] — отредактированные пользователем фразы.
    """
    progress = progress_cb or _noop_progress
    try:
        import cv2
        cv2.setNumThreads(config.performance_threads())
    except Exception:  # noqa: BLE001
        pass
    source = Path(source_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = int(fps or config.FPS)
    info = media.probe(source)
    sw, sh = int(info["width"]), int(info["height"])
    src_fps = float(info.get("fps") or fps)
    start = max(0.0, float(start))
    end = min(float(info["duration"]), float(end))
    if end - start < 0.5:
        raise ValueError("Слишком короткий фрагмент для рендера.")
    dur = end - start
    target_aspect = width / float(height)
    src_aspect = sw / float(sh) if sh else target_aspect

    tmp = config.WORK_DIR / "render_tmp" / f"{out.stem}_{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        subs_name = None
        if subs and (words or title or cues is not None):
            ass_text = subtitles.build_ass(words or [], title, dur, width, height, cues=cues)
            if ass_text.strip():
                (tmp / "subs.ass").write_text(ass_text, encoding="utf-8")
                subs_name = "subs.ass"

        used_mode = mode
        track: dict[str, Any] | None = None
        if mode == "auto":
            if src_aspect <= target_aspect + 0.03:
                used_mode = "fit"
            else:
                progress(2.0, "ищу лицо в кадре")
                track = detect_face_track(source, start, end, src_fps)
                ratio = len(track["points"]) / max(1, track["samples"])
                used_mode = "crop" if (len(track["points"]) >= 2 and ratio >= 0.2) else "blur"
        elif mode == "crop":
            if src_aspect <= target_aspect + 0.03:
                used_mode = "fit"
            else:
                progress(2.0, "ищу лицо в кадре")
                track = detect_face_track(source, start, end, src_fps)
                if len(track["points"]) < 2:
                    used_mode = "blur"
        elif mode == "fit" and src_aspect > target_aspect + 0.03:
            used_mode = "blur"

        if used_mode == "crop" and track and track["points"]:
            progress(8.0, "рендерю активный кроп")
            _render_crop(source, start, end, out, width, height, fps, subs_name, tmp, info, track, crf, preset, progress)
        else:
            progress(10.0, "рендерю кадр")
            _render_simple(source, start, dur, out, width, height, fps, subs_name, tmp,
                           "fit" if used_mode == "fit" else "blur", crf, preset)
        if not out.exists() or out.stat().st_size < 1000:
            raise RuntimeError("ffmpeg не создал выходной файл.")
        progress(100.0, "готово")
        return used_mode
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
