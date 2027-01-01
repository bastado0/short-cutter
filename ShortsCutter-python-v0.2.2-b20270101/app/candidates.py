"""Генерация кандидатов-фрагментов из слов транскрипта."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from . import config

SENTENCE_END = (".", "!", "?", "…")


@dataclass
class Sentence:
    start: float
    end: float
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)


def _clean_word(w: dict[str, Any]) -> str:
    return str(w.get("word", "")).strip()


def split_sentences(words: list[dict[str, Any]]) -> list[Sentence]:
    """Собирает предложения по знакам конца предложения, паузам и длине."""
    words = [w for w in words if _clean_word(w) and float(w["end"]) > float(w["start"])]
    words.sort(key=lambda w: float(w["start"]))
    sentences: list[Sentence] = []
    cur: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal cur
        if not cur:
            return
        text = " ".join(_clean_word(w) for w in cur).strip()
        sentences.append(Sentence(float(cur[0]["start"]), float(cur[-1]["end"]), text, list(cur)))
        cur = []

    for idx, w in enumerate(words):
        cur.append(w)
        nxt = words[idx + 1] if idx + 1 < len(words) else None
        text = _clean_word(w)
        gap_after = (float(nxt["start"]) - float(w["end"])) if nxt else 999.0
        ends_punct = text.endswith(SENTENCE_END)
        long_enough = len(cur) >= 4
        if (ends_punct and (long_enough or gap_after > 0.35)) or (gap_after > 0.85 and len(cur) >= 3) or len(cur) >= 28:
            flush()
    flush()
    return sentences


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _clip_words_relative(words: list[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    dur = end - start
    out: list[dict[str, Any]] = []
    for w in words:
        ws, we = float(w["start"]), float(w["end"])
        if we <= start + 0.02 or ws >= end - 0.05:
            continue
        rel_s = _clamp(ws - start, 0.0, dur)
        rel_e = _clamp(we - start, rel_s + 0.05, dur)
        out.append({"start": round(rel_s, 3), "end": round(rel_e, 3), "word": _clean_word(w)})
    return out


def _make_candidate(words, sent_from: int, sent_to: int, sentences: list[Sentence], total: float) -> dict[str, Any]:
    first, last = sentences[sent_from], sentences[sent_to]
    prev_end = sentences[sent_from - 1].end if sent_from > 0 else 0.0
    next_start = sentences[sent_to + 1].start if sent_to + 1 < len(sentences) else total
    lead = min(0.18, max(0.0, (first.start - prev_end) * 0.45))
    tail = min(0.32, max(0.0, (next_start - last.end) * 0.45))
    start = max(0.0, first.start - lead)
    end = min(total, last.end + tail)
    # не даём захватить слова соседних предложений
    if sent_from > 0:
        start = max(start, prev_end + 0.01)
    if sent_to + 1 < len(sentences):
        end = min(end, next_start - 0.01)
    start, end = round(start, 3), round(end, 3)
    text = " ".join(s.text for s in sentences[sent_from:sent_to + 1]).strip()
    return {
        "start": start,
        "end": end,
        "duration": round(end - start, 3),
        "text": text,
        "words": _clip_words_relative(words, start, end),
        "sentences": sent_to - sent_from + 1,
    }


def _fallback_windows(total: float) -> list[dict[str, Any]]:
    if total < 4:
        return []
    if total <= config.CLIP_MAX:
        return [{"start": 0.0, "end": round(total, 3), "duration": round(total, 3), "text": "",
                 "words": [], "sentences": 0}]
    out: list[dict[str, Any]] = []
    span = min(config.CLIP_TARGET, config.CLIP_MAX - 2)
    step = max(span * 0.8, config.CLIP_MIN)
    start = 0.0
    while start + 4 <= total and len(out) < 8:
        end = min(total, start + span)
        out.append({"start": round(start, 3), "end": round(end, 3), "duration": round(end - start, 3),
                    "text": "", "words": [], "sentences": 0})
        if end >= total:
            break
        start += step
    return out


def build_candidates(words: list[dict[str, Any]], total_duration: float,
                     min_dur: float | None = None, max_dur: float | None = None,
                     target: float | None = None) -> list[dict[str, Any]]:
    """Возвращает сырые окна-кандидаты (до скоринга и NMS)."""
    min_dur = config.CLIP_MIN if min_dur is None else min_dur
    max_dur = config.CLIP_MAX if max_dur is None else max_dur
    target = config.CLIP_TARGET if target is None else target
    sentences = split_sentences(words)
    if not sentences:
        return _fallback_windows(total_duration)

    windows: list[dict[str, Any]] = []
    n = len(sentences)
    for i in range(n):
        best: tuple[int, float, float] | None = None  # (j, duration, |dur-target|)
        for j in range(i, n):
            dur = sentences[j].end - sentences[i].start
            if dur > max_dur:
                break
            if dur >= min_dur:
                diff = abs(dur - target)
                if best is None or diff < best[2]:
                    best = (j, dur, diff)
        if best is not None:
            windows.append(_make_candidate(words, i, best[0], sentences, total_duration))

    # если ни одно окно не дотянуло до min_dur (очень короткое видео) — берём всё целиком
    if not windows and sentences:
        whole = Sentence(sentences[0].start, sentences[-1].end, " ".join(s.text for s in sentences),
                         [w for s in sentences for w in s.words])
        cand = _make_candidate(words, 0, 0, [whole], total_duration)
        windows.append(cand)

    # убираем дубли по (start,end)
    seen: set[tuple[float, float]] = set()
    uniq: list[dict[str, Any]] = []
    for c in windows:
        key = (round(c["start"], 1), round(c["end"], 1))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def _text_between(words: list[dict[str, Any]], start: float, end: float) -> str:
    parts: list[str] = []
    for w in words:
        if float(w["end"]) <= start + 0.02 or float(w["start"]) >= end - 0.05:
            continue
        token = _clean_word(w)
        if token:
            parts.append(token)
    return " ".join(parts).strip()


def coverage_bounds(sentences: list[Sentence], total: float,
                    min_dur: float, max_dur: float, target: float) -> list[tuple[float, float]]:
    """Границы последовательных клипов, покрывающих [0, total] без пропусков и наложений.

    Число клипов подбирается около target, но каждый не длиннее max_dur (и, если хватает
    хронометража, не короче min_dur). Внутренние границы по возможности ставятся на конец
    предложения (или хотя бы слова), чтобы не рвать речь и субтитры.
    """
    total = float(total)
    if total <= 0:
        return []
    max_dur = max(0.1, float(max_dur))
    min_dur = max(0.0, float(min_dur))
    target = _clamp(float(target), 0.1, max_dur)
    k = max(1, int(math.ceil(total / max_dur)), int(round(total / target)))
    if min_dur > 0 and total >= min_dur:
        # не мельчить: клипов не больше, чем помещается min_dur; но в max_dur всё должно уместиться
        k = max(1, min(k, int(math.floor(total / min_dur))))
        k = max(k, int(math.ceil(total / max_dur)))
    sent_ends = sorted({round(s.end, 3) for s in sentences if 0.5 < s.end < total - 0.5})
    word_ends = sorted({
        round(float(w["end"]), 3)
        for s in sentences for w in s.words
        if 0.5 < float(w["end"]) < total - 0.5
    })
    bounds: list[float] = [0.0]
    prev = 0.0
    for i in range(1, k):
        r = k - i
        ideal = prev + (total - prev) / (r + 1)
        lo = max(prev + 0.05, total - r * max_dur)
        hi = min(total - 0.05, prev + max_dur)
        if total >= min_dur * k:
            lo = max(lo, prev + min_dur)
            hi = min(hi, total - r * min_dur)
        if lo <= hi:
            ideal = _clamp(ideal, lo, hi)
            in_sent = [e for e in sent_ends if lo <= e <= hi]
            in_word = [e for e in word_ends if lo <= e <= hi]
            if in_sent:
                end = min(in_sent, key=lambda e: abs(e - ideal))
            elif in_word:
                end = min(in_word, key=lambda e: abs(e - ideal))
            else:
                end = ideal
        else:
            end = _clamp(ideal, prev + 0.05, total - 0.05)
        end = round(max(prev + 0.05, min(float(end), total - 0.05)), 3)
        bounds.append(end)
        prev = end
    bounds.append(round(total, 3))
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def build_coverage_candidates(words: list[dict[str, Any]], total_duration: float,
                              min_dur: float | None = None, max_dur: float | None = None,
                              target: float | None = None) -> list[dict[str, Any]]:
    """Клипы «нарезка всего видео»: весь хронометраж [0, total] без пропусков."""
    min_dur = config.CLIP_MIN if min_dur is None else min_dur
    max_dur = config.CLIP_MAX if max_dur is None else max_dur
    target = config.CLIP_TARGET if target is None else target
    total = float(total_duration)
    if total < 4.0:
        return []
    sentences = split_sentences(words)
    out: list[dict[str, Any]] = []
    for start, end in coverage_bounds(sentences, total, min_dur, max_dur, target):
        start, end = round(start, 3), round(end, 3)
        out.append({
            "start": start,
            "end": end,
            "duration": round(end - start, 3),
            "text": _text_between(words, start, end),
            "words": _clip_words_relative(words, start, end),
            "sentences": 0,
        })
    return out


def overlap_ratio(a: dict[str, Any], b: dict[str, Any]) -> float:
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    shortest = max(1e-6, min(a["end"] - a["start"], b["end"] - b["start"]))
    return inter / shortest


def nms(candidates: list[dict[str, Any]], max_n: int | None = None, threshold: float = 0.55) -> list[dict[str, Any]]:
    """Оставляет самые высокооценённые непересекающиеся (по порогу) фрагменты."""
    max_n = config.MAX_CANDIDATES if max_n is None else max_n
    ordered = sorted(candidates, key=lambda c: (-(c.get("score") or 0.0), c["start"]))
    accepted: list[dict[str, Any]] = []
    for c in ordered:
        if all(overlap_ratio(c, a) < threshold for a in accepted):
            accepted.append(c)
        if len(accepted) >= max_n:
            break
    return accepted
