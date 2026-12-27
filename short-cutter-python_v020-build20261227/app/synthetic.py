"""Генератор синтетического тестового видео (TTS Windows + ffmpeg), чтобы проверять конвейер без чужих прав."""
from __future__ import annotations

import json
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path

from . import config, media

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

SYNTH_SCRIPT: list[dict[str, str]] = [
    {
        "label": "boring_intro",
        "text": "И вот мы снова собрались поговорить про продуктивность. В прошлом выпуске мы обсуждали расписание и списки задач. "
                "Сегодня я хочу продолжить эту тему и рассказать ещё несколько мыслей, которые могут быть полезны.",
    },
    {
        "label": "strong_hook_multitasking",
        "text": "Почему ты делаешь сто дел в день, но к вечеру не можешь вспомнить ни одного результата? Ответ шокирует: "
                "твой мозг не перегружен работой, он перегружен переключениями. Каждое переключение между задачами съедает "
                "до двадцати трёх минут концентрации. Вот почему три коротких блока по сорок минут дают больше, чем восемь часов в режиме многозадачности.",
    },
    {
        "label": "strong_listicle_three_mistakes",
        "text": "Три ошибки, которые убивают твою концентрацию. Первая — ты держишь телефон на столе, даже когда он выключен. "
                "Вторая — ты начинаешь день с почты и новостей, а не с самой важной задачи. Третья — ты пытаешься работать в шуме "
                "и думаешь, что привыкнешь. Запомни: внимание не восстанавливается силой воли, оно восстанавливается тишиной.",
    },
    {
        "label": "boring_continuation",
        "text": "Кроме того, есть ещё одна важная вещь, о которой мы говорили в прошлом видео. Она связана с тем, как мы планируем "
                "свой день. Некоторые люди используют бумажные ежедневники, а некоторые приложения. И тот и другой подход имеет свои плюсы.",
    },
    {
        "label": "strong_story_two_hours",
        "text": "Представь, что у тебя осталось всего два часа, чтобы закончить проект, от которого зависит твоя карьера. "
                "Что ты сделаешь в первую очередь? Большинство людей начинают проверять сообщения и наводить порядок на рабочем столе. "
                "Это ловушка. Настоящий профессионал сначала делает один самый важный шаг, а всё остальное откладывает. "
                "И знаешь, что самое смешное? Проект почти всегда занимает меньше времени, чем страх перед ним.",
    },
    {
        "label": "weak_ending",
        "text": "Так что вот такие дела. Надеюсь, вам было интересно. Если хотите, напишите в комментариях, что вы думаете. До встречи в следующем видео.",
    },
]


def _sapi_wavs(texts: list[str], out_dir: Path, voice: str) -> list[Path]:
    txt_files: list[Path] = []
    wav_files: list[Path] = []
    for i, text in enumerate(texts):
        tf = out_dir / f"seg_{i}.txt"
        wf = out_dir / f"seg_{i}.wav"
        tf.write_text(text, encoding="utf-8")
        txt_files.append(tf)
        wav_files.append(wf)
    pairs = ", ".join(
        "@('{}','{}')".format(str(tf).replace("'", "''"), str(wf).replace("'", "''"))
        for tf, wf in zip(txt_files, wav_files)
    )
    voice_escaped = voice.replace("'", "''")
    ps = f"""$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {{ $s.SelectVoice('{voice_escaped}') }} catch {{
  $ru = $s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Culture.Name -like 'ru-*' }} | Select-Object -First 1
  if ($ru) {{ $s.SelectVoice($ru.VoiceInfo.Name) }}
}}
$s.Rate = 0
$pairs = @({pairs})
foreach ($p in $pairs) {{
  $txt = [IO.File]::ReadAllText($p[0], [Text.Encoding]::UTF8)
  $s.SetOutputToWaveFile($p[1])
  $s.Speak($txt)
}}
$s.Dispose()
Write-Output 'OK'
"""
    ps1 = out_dir / "tts.ps1"
    ps1.write_text(ps, encoding="utf-8-sig")
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        creationflags=config.process_creationflags(),
    )
    if proc.returncode != 0 or any(not w.exists() or w.stat().st_size < 1000 for w in wav_files):
        raise RuntimeError("Не удалось синтезировать речь через Windows SAPI:\n" + (proc.stderr or proc.stdout)[-1000:])
    return wav_files


def _concat_wavs(wavs: list[Path], gap: float, out_wav: Path) -> tuple[float, list[tuple[float, float]]]:
    spans: list[tuple[float, float]] = []
    cursor = 0.0
    params = None
    silence = b""
    chunks: list[bytes] = []
    for i, wf in enumerate(wavs):
        with wave.open(str(wf), "rb") as w:
            if params is None:
                params = w.getparams()
                silence = b"\x00" * int(params.framerate * gap) * params.sampwidth * params.nchannels
            data = w.readframes(w.getnframes())
            dur = w.getnframes() / float(w.getframerate())
        if params is None:
            raise RuntimeError("Пустой WAV")
        spans.append((cursor, cursor + dur))
        chunks.append(data)
        cursor += dur
        if i < len(wavs) - 1:
            chunks.append(silence)
            cursor += gap
    with wave.open(str(out_wav), "wb") as out:
        out.setnchannels(params.nchannels)
        out.setsampwidth(params.sampwidth)
        out.setframerate(params.framerate)
        for c in chunks:
            out.writeframes(c)
    return cursor, spans


def generate_synthetic(out_name: str | None = None, voice: str = "Microsoft Irina Desktop") -> dict:
    """Создаёт синтетический «подкаст» 16:9 с TTS-озвучкой в data/inbox."""
    config.ensure_dirs()
    run_dir = config.SYNTH_DIR / f"run_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    texts = [s["text"] for s in SYNTH_SCRIPT]
    wavs = _sapi_wavs(texts, run_dir, voice)
    gap = 0.45
    combined = run_dir / "combined.wav"
    total, spans = _concat_wavs(wavs, gap, combined)
    filename = out_name or f"synthetic_podcast_{uuid.uuid4().hex[:6]}.mp4"
    out_path = config.INBOX_DIR / media.safe_filename(filename)
    if out_path.exists():
        out_path.unlink()

    dur = round(total + 0.2, 3)
    fonts_cwd = Path("C:/Windows/Fonts")
    filter_complex = (
        "[1:a]showwaves=s=1120x300:mode=cline:rate=30:colors=0x38bdf8|0xf472b6,format=rgba[w];"
        "[0:v]drawtext=fontfile=arialbd.ttf:text='SYNTHETIC TEST SOURCE':fontcolor=white@0.9:fontsize=36:"
        "x=(w-text_w)/2:y=64,drawtext=fontfile=arial.ttf:text='TTS podcast for shorts-cutter':"
        "fontcolor=white@0.55:fontsize=22:x=(w-text_w)/2:y=112[bg];"
        "[bg][w]overlay=(W-w)/2:(H-h)/2+30[v]"
    )
    cmd = [
        config.ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=0x0f172a:s=1280x720:r=30:d={dur}",
        "-i", str(combined),
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-t", f"{dur}", "-shortest", "-movflags", "+faststart",
        str(out_path),
    ]
    cwd = fonts_cwd if fonts_cwd.exists() else None
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", creationflags=config.process_creationflags())
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError("ffmpeg не собрал синтетическое видео:\n" + (proc.stderr or "")[-1500:])

    segments = [
        {"label": seg["label"], "start": round(a, 2), "end": round(b, 2), "text": seg["text"]}
        for seg, (a, b) in zip(SYNTH_SCRIPT, spans)
    ]
    meta = {"path": str(out_path), "duration": dur, "segments": segments,
            "note": "Синтетика: TTS-речь + тестовый визуал. Права чистые."}
    (config.SYNTH_DIR / "last_generated.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta
