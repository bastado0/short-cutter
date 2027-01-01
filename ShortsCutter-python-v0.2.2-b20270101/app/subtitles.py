"""Генерация субтитров ASS (крупные фразы + акценты + заголовок-хук)."""
from __future__ import annotations

import math
import re
from typing import Any

ACCENT = r"{\c&H0000E6FF&}"   # жёлтый (ASS = BBGGRR)
WHITE = r"{\c&H00FFFFFF&}"
RESET = r"{\rCaption}"
MAX_CUES = 200
MAX_CUE_CHARS = 160

POWER_STEMS = (
    "секрет", "ошибк", "ошиба", "шок", "правд", "бесплатн", "никогда", "всегда", "главн", "почему",
    "зачем", "деньг", "миллион", "миллиард", "тысяч", "лучш", "худш", "опасн", "провал", "успех",
    "смешн", "смешно", "невероят", "запрещ", "тайн", "вывод", "запомни", "внимание", "стоп", "риск",
    "офиг", "круто", "безум", "странн", "невозмож", "главное", "суть", "итог", "результат", "правило",
    "ошибка", "три", "два", "пять", "десять", "сто", "первый", "второй", "третий",
)
PUNCT_END = (".", "!", "?", "…", ";", ":")


def _ts(t: float) -> str:
    total_cs = max(0, int(round(t * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean(text: str) -> str:
    text = re.sub(r"[{}\\]", "", text or "")
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def _is_accent(word: str) -> bool:
    low = word.lower()
    if re.search(r"\d", low):
        return True
    tok = re.sub(r"[^а-яёa-z]", "", low)
    return any(tok.startswith(stem) for stem in POWER_STEMS)


def _wrap_title(title: str, max_chars: int = 28, max_lines: int = 2) -> list[str]:
    words = _clean(title).split()
    if not words:
        return []
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = (cur + " " + w).strip()
        if cur and len(cand) > max_chars:
            lines.append(cur)
            cur = w
            if len(lines) == max_lines:
                break
        else:
            cur = cand
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if len(lines) == max_lines:
        # если остались слова — последняя строка обрезается с многоточием
        used = sum(len(l.split()) for l in lines)
        if used < len(words):
            last = lines[-1]
            lines[-1] = (last[: max_chars - 1].rstrip() + "…") if len(last) >= max_chars else (last + "…")
    return lines


def chunk_words(words: list[dict[str, Any]], max_words: int = 3, max_chars: int = 19,
                max_dur: float = 2.6) -> list[dict[str, Any]]:
    """Группирует слова в короткие фразы для экрана."""
    chunks: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0

    def flush() -> None:
        nonlocal cur, cur_len
        if cur:
            chunks.append({"start": float(cur[0]["start"]), "end": float(cur[-1]["end"]), "words": list(cur)})
        cur, cur_len = [], 0

    for w in words:
        text = _clean(str(w.get("word", "")))
        if not text:
            continue
        ws, we = float(w.get("start", 0)), float(w.get("end", 0))
        if we <= ws:
            we = ws + 0.15
        prev_end = float(cur[-1]["end"]) if cur else None
        gap = (ws - prev_end) if prev_end is not None else 0.0
        chunk_dur = (we - float(cur[0]["start"])) if cur else 0.0
        cand_len = cur_len + (1 if cur_len else 0) + len(text)
        if cur and (len(cur) >= max_words or cand_len > max_chars or gap > 0.6 or chunk_dur > max_dur
                    or (cur and _clean(str(cur[-1].get("word", ""))).endswith(PUNCT_END))):
            flush()
        cur.append({"start": ws, "end": we, "word": text})
        cur_len += (1 if cur_len else 0) + len(text)
        if text.endswith((".", "!", "?", "…")):
            flush()
    flush()
    return chunks


def _chunk_text(chunk: dict[str, Any], uppercase: bool = True) -> str:
    parts: list[str] = []
    for w in chunk["words"]:
        word = _clean(w["word"])
        if uppercase:
            word = word.upper()
        if _is_accent(w["word"]):
            word = ACCENT + word + WHITE
        parts.append(word)
    return " ".join(parts)


def _styled_text(text: str) -> str:
    """Текст ручной фразы в том же стиле, что и автосубтитры: капс + акценты."""
    cleaned = _clean(text)
    if not cleaned:
        return ""
    parts: list[str] = []
    for word in cleaned.split():
        shown = word.upper()
        if _is_accent(word):
            shown = ACCENT + shown + WHITE
        parts.append(shown)
    return " ".join(parts)


def auto_cues(words: list[dict[str, Any]] | None, duration: float | None = None) -> list[dict[str, Any]]:
    """Автоматические фразы субтитров (для редактора и сброса к авто)."""
    out: list[dict[str, Any]] = []
    for chunk in chunk_words(words or []):
        start = max(0.0, float(chunk["start"]))
        end = float(chunk["end"])
        if duration is not None and duration > 0:
            if start >= duration:
                continue
            if end > duration:
                end = duration
            elif end <= start:
                end = min(duration, start + 0.05)
        if end <= start:
            end = start + 0.15
        text = " ".join(_clean(str(w.get("word", ""))) for w in chunk["words"]).strip().upper()
        if not text:
            continue
        out.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    return out


def normalize_cues(cues: Any, duration: float) -> list[dict[str, Any]]:
    """Проверяет и нормализует ручные субтитры: список {start, end, text}."""
    if not isinstance(cues, list):
        raise ValueError("Субтитры должны быть списком фраз.")
    if len(cues) > MAX_CUES:
        raise ValueError(f"Слишком много фраз субтитров (максимум {MAX_CUES}).")
    dur = float(duration or 0.0)
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(cues, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Фраза #{idx}: неверный формат данных.")
        try:
            start = float(item.get("start"))
            end = float(item.get("end"))
        except (TypeError, ValueError):
            raise ValueError(f"Фраза #{idx}: время начала и конца должно быть числом.")
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"Фраза #{idx}: время должно быть конечным числом.")
        if start < 0:
            raise ValueError(f"Фраза #{idx}: начало не может быть отрицательным.")
        if end <= start:
            raise ValueError(f"Фраза #{idx}: конец должен быть больше начала.")
        if dur > 0 and start >= dur:
            raise ValueError(f"Фраза #{idx}: начало выходит за длительность клипа ({dur:.2f} с).")
        if dur > 0 and end > dur + 0.001:
            raise ValueError(f"Фраза #{idx}: конец выходит за длительность клипа ({dur:.2f} с).")
        text = _clean(str(item.get("text") or ""))
        if not text:
            raise ValueError(f"Фраза #{idx}: пустой текст.")
        if len(text) > MAX_CUE_CHARS:
            raise ValueError(f"Фраза #{idx}: текст длиннее {MAX_CUE_CHARS} символов.")
        out.append({"start": round(max(0.0, start), 3), "end": round(min(end, dur) if dur > 0 else end, 3),
                    "text": text})
    out.sort(key=lambda c: (c["start"], c["end"]))
    for prev, cur in zip(out, out[1:]):
        if cur["start"] < prev["end"] - 0.001:
            raise ValueError(
                f"Фразы пересекаются по времени: «{prev['text'][:24]}» и «{cur['text'][:24]}»."
            )
    return out


def build_ass(words: list[dict[str, Any]], title: str, duration: float,
              width: int, height: int, cues: list[dict[str, Any]] | None = None) -> str:
    """Собирает ASS-файл под конкретное разрешение (1080x1920 или 540x960).

    cues=None — автоматические субтитры из слов Whisper; cues=[] — без фраз
    (заголовок-хук остаётся); cues=[...] — отредактированные пользователем фразы.
    """
    s = width / 1080.0
    cap_font = round(64 * s)
    cap_outline = max(2, round(5 * s))
    cap_shadow = max(1, round(2 * s))
    cap_margin_v = round(350 * s)
    cap_margin_h = round(50 * s)
    hook_font = round(50 * s)
    hook_outline = max(2, round(4 * s))
    hook_margin_v = round(190 * s)
    hook_margin_h = round(50 * s)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Arial Black,{cap_font},&H00FFFFFF,&H0000E6FF,&H00141414,&H96000000,-1,0,0,0,100,100,0,0,1,{cap_outline},{cap_shadow},2,{cap_margin_h},{cap_margin_h},{cap_margin_v},1
Style: Hook,Arial Black,{hook_font},&H00FFFFFF,&H0000E6FF,&H00141414,&H96000000,-1,0,0,0,100,100,0,0,1,{hook_outline},{cap_shadow},8,{hook_margin_h},{hook_margin_h},{hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    if title and duration > 0:
        lines = _wrap_title(title)
        if lines:
            hook_end = min(duration, 6.0)
            text = r"\N".join(lines)
            events.append(f"Dialogue: 1,{_ts(0)},{_ts(hook_end)},Hook,,0,0,0,,{text}")

    if cues is not None:
        ordered = sorted(cues, key=lambda c: (float(c.get("start", 0.0)), float(c.get("end", 0.0))))
        for cue in ordered:
            try:
                start = max(0.0, float(cue.get("start", 0.0)))
                end = float(cue.get("end", 0.0))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(start) and math.isfinite(end)) or start >= duration:
                continue
            end = min(duration, max(end, start + 0.05))
            if end <= start:
                continue
            text = _styled_text(str(cue.get("text") or ""))
            if not text:
                continue
            events.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Caption,,0,0,0,,{text}")
    else:
        chunks = chunk_words(words or [])
        for i, chunk in enumerate(chunks):
            start = max(0.0, float(chunk["start"]))
            if start >= duration:
                continue
            end = min(duration, float(chunk["end"]) + 0.16)
            if i + 1 < len(chunks):
                nxt = max(0.0, float(chunks[i + 1]["start"]))
                end = min(end, max(start + 0.05, nxt))
            end = max(end, start + 0.05)
            text = _chunk_text(chunk)
            if not text:
                continue
            events.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Caption,,0,0,0,,{text}")

    return header + "\n".join(events) + ("\n" if events else "")
