"""Признаки фрагмента: текст, тайминги, аудио. Полностью офлайн, без LLM."""
from __future__ import annotations

import math
import re
from typing import Any

from . import config

# ---------------------------------------------------------------------------
# Словари (русский + английский). Стем-матчинг по началу токена.
# ---------------------------------------------------------------------------
QUESTION_WORDS = {
    "почему", "зачем", "как", "что", "кто", "где", "когда", "сколько", "какой", "какая",
    "какое", "какие", "чей", "чья", "разве", "неужели", "правда", "можно", "стоит",
    "why", "how", "what", "who", "where", "when", "which", "did", "do", "does", "is", "are",
}
HOOK_STARTERS = {
    "почему", "зачем", "как", "что", "кто", "где", "когда", "сколько", "представь", "представьте",
    "вообрази", "смотри", "слушай", "стоп", "знаешь", "знаете", "помнишь", "никогда", "всегда",
    "никто", "каждый", "самое", "самый", "самая", "главное", "секрет", "ошибка", "правда", "миф",
    "вот", "если", "ты", "вы", "три", "два", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    "десять", "сто", "несколько", "существует", "оказывается", "невозможно", "однажды", "недавно",
    "запомни", "запомните", "перестань", "хватит", "именно", "только", "вряд", "разве", "неужели",
    "why", "how", "what", "stop", "imagine", "never", "nobody", "everyone", "secret", "mistake",
}
STRONG_A_PHRASES = ("а что если", "а если", "а знаешь", "а знаете", "а вот", "а представляешь", "а представляете")
ANAPHORA_START = {
    "и", "а", "но", "ну", "так", "вот", "это", "этот", "эта", "эти", "он", "она", "оно", "они",
    "его", "ее", "её", "их", "там", "тогда", "поэтому", "потому", "также", "тоже", "ещё", "еще",
    "кстати", "значит", "короче", "типа", "то", "был", "была", "было", "были", "мы",
    "and", "but", "so", "it", "he", "she", "they", "this", "that", "then", "also", "because",
    "well", "actually", "we", "our",
}
STRONG_A_PREFIXES = ("а что если", "а если", "а вот", "а знаешь", "а знаете")
NOT_ANAPHORA_PREFIXES = ("вот почему", "вот как", "вот что", "вот три", "вот пять")

CURIOSITY_STEMS = (
    "почему", "зачем", "секрет", "тайн", "скрыва", "загадк", "неожидан", "оказыва", "правд",
    "миф", "ошибк", "ошиба", "шокиру", "запрещ", "невозмож", "невероятн", "интриг", "раскро",
    "расскажу", "покажу", "объясню", "на самом деле", "дело в том", "вот почему", "вот как",
    "why", "secret", "hidden", "truth", "mistake", "never", "nobody", "what if", "actually",
)
EMOTION_STEMS = (
    "шок", "ужас", "страх", "страшн", "смешн", "смешно", "скандал", "трагед", "любов", "ненавист",
    "бешен", "восторг", "круто", "офиг", "невероят", "удивительн", "уникальн", "лучш", "худш",
    "опасн", "риск", "провал", "успех", "деньг", "богат", "бедн", "срочно", "бесплатн", "боль",
    "смерт", "спас", "побед", "поражен", "слез", "плак", "радост", "счаст", "гордост", "стыд",
    "ревност", "гнев", "ярост", "паник", "стресс", "кайф", "обожа", "ненавиж", "сенсац", "драм",
    "конфликт", "абсурд", "странн", "безум", "кошмар", "восторг", "эмоц", "чувств", "сердц",
    "shock", "crazy", "insane", "amazing", "best", "worst", "danger", "fear", "love", "hate",
)
SUPERLATIVE_STEMS = ("лучш", "худш", "самый", "самая", "самое", "никогда", "всегда", "никто", "невозможно", "best", "worst", "never", "always")
SPECIFICITY_STEMS = ("процент", "рубл", "доллар", "тысяч", "миллион", "миллиард", "половин", "двой", "трой", "десятк", "сотн")
NUMBER_WORDS = {
    "один", "одна", "одно", "два", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    "десять", "одиннадцать", "двенадцать", "двадцать", "тридцать", "сорок", "пятьдесят", "сто",
    "тысяча", "тысячи", "тысяч", "миллион", "миллиона", "миллионов", "миллиард", "первый", "второй",
    "третий", "half", "ten", "three", "five", "hundred", "thousand", "million", "billion",
}
SECOND_PERSON = {"ты", "тебя", "тебе", "тобой", "твой", "твоя", "твоё", "твое", "твои", "вы", "вас", "вам", "вами", "ваш", "ваша", "ваше", "ваши", "you", "your"}
END_FILLERS = {"и", "а", "но", "или", "что", "чтобы", "потому", "когда", "если", "который", "которая", "которые", "которое", "это", "вот", "так", "ну", "в", "на", "с", "к", "о", "об", "про", "для", "то", "как", "чем", "тем", "же", "ли", "бы", "не", "ни", "and", "but", "or", "that", "because", "when", "if", "the", "a", "to", "of", "in", "on"}

PAYOFF_PATTERNS = (
    "вот почему", "вот как", "в итоге", "так что", "поэтому", "вывод", "запомни", "запомните",
    "главное", "секрет в том", "дело в том", "оказывается", "на самом деле", "именно", "результат",
    "правило", "формула", "выход", "решение", "значит", "суть в том", "вывод прост",
)
CTA_PATTERNS = (
    "напиши", "напишите", "комментар", "подпиш", "лайк", "сохрани", "сохраните", "попробуй",
    "попробуйте", "проверь", "проверьте", "ответь", "как ты думаешь", "а ты", "а вы", "согласен",
    "сталкивал", "было такое", "поделись", "делись", "отвечай", "comment", "subscribe", "follow",
)
STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все", "она", "так",
    "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по", "только", "ее", "мне", "было",
    "вот", "от", "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг",
    "ли", "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь", "опять", "уж",
    "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "может", "они", "тут", "где", "есть",
    "надо", "ней", "для", "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего",
    "раз", "тоже", "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому", "этого",
    "какой", "совсем", "ним", "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее",
    "сейчас", "были", "куда", "зачем", "всех", "никогда", "можно", "при", "наконец", "два", "об",
    "другой", "хоть", "после", "над", "больше", "тот", "через", "эти", "нас", "про", "всего", "них",
    "какая", "много", "разве", "три", "эту", "моя", "впрочем", "хорошо", "свою", "этой", "перед",
    "иногда", "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда", "конечно", "всю",
    "между", "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were", "have",
    "has", "but", "not", "they", "from", "what", "when", "how", "why", "who", "will", "just", "about",
    "into", "than", "then", "them", "there", "their", "its", "it's", "don't", "can", "could", "would",
    "should", "really", "very", "much", "some", "more", "most", "like", "also", "because", "been",
}
WORD_RE = re.compile(r"[а-яёa-z0-9]+(?:[-'][а-яёa-z0-9]+)*", re.IGNORECASE)

FACTOR_WEIGHTS = {
    "hook": 0.28,
    "curiosity": 0.16,
    "emotion": 0.14,
    "specificity": 0.10,
    "pacing": 0.13,
    "self_contained": 0.11,
    "length_fit": 0.08,
}


def clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text or "")]


def split_sentences_text(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def _stem_hits(tokens: list[str], stems: tuple[str, ...] | set[str]) -> list[str]:
    hits: list[str] = []
    for stem in stems:
        if " " in stem:
            continue
        for t in tokens:
            if t.startswith(stem) and stem not in hits:
                hits.append(stem)
                break
    return hits


def _contains_any(text_low: str, patterns: tuple[str, ...]) -> list[str]:
    return [p for p in patterns if p in text_low]


def audio_stats(samples: Any, sr: int, start: float, end: float) -> dict[str, float] | None:
    """Статистика громкости/тишины по фрагменту 16 кГц mono."""
    try:
        import numpy as np
    except Exception:
        return None
    if samples is None or len(samples) == 0:
        return None
    i0 = max(0, int(start * sr))
    i1 = min(len(samples), int(end * sr))
    seg = samples[i0:i1]
    frame = int(sr * 0.1)
    n_frames = len(seg) // frame
    if n_frames < 3:
        return None
    frames = seg[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(frames.astype("float64") ** 2, axis=1) + 1e-12)
    p90 = float(np.percentile(rms, 90))
    mean_rms = float(np.mean(rms))
    threshold = max(0.006, 0.12 * p90)
    silence_ratio = float(np.mean(rms < threshold))
    dynamic = float(np.std(rms) / (mean_rms + 1e-9))
    return {
        "silence_ratio": round(silence_ratio, 4),
        "mean_rms": round(mean_rms, 5),
        "p90_rms": round(p90, 5),
        "dynamic": round(dynamic, 4),
    }


def make_title(text: str, max_len: int = 78) -> str:
    sents = split_sentences_text(text)
    if not sents:
        return ""
    title = sents[0]
    if len(tokenize(title)) < 4 and len(sents) > 1:
        title = f"{title} {sents[1]}"
    title = re.sub(r"\s+", " ", title).strip()
    if title.endswith("."):
        title = title[:-1]
    if len(title) > max_len:
        cut = title[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-—")
        title = cut + "…"
    if title:
        title = title[0].upper() + title[1:]
    return title or "Фрагмент"


def make_hashtags(text: str) -> str:
    toks = [t for t in tokenize(text) if len(t) >= 4 and t not in STOPWORDS and not t.isdigit()]
    freq: dict[str, int] = {}
    for t in toks:
        freq[t] = freq.get(t, 0) + 1
    top = sorted(freq, key=lambda t: (-freq[t], toks.index(t)))[:3]
    return " ".join(["#shorts"] + [f"#{t}" for t in top])


def make_description(text: str, hashtags: str) -> str:
    return (text or "").strip() + ("\n\n" + hashtags if hashtags else "")


def extract_features(text: str, words: list[dict[str, Any]], duration: float,
                     audio: dict[str, float] | None = None) -> dict[str, Any]:
    text = (text or "").strip()
    tokens = tokenize(text)
    low = text.lower()
    sentences = split_sentences_text(text)
    first_sentence = sentences[0] if sentences else ""
    sents_n = len(sentences)

    hook_words = [w for w in (words or []) if float(w.get("start", 0)) < 3.0]
    hook_3s = " ".join(str(w.get("word", "")).strip() for w in hook_words).strip()
    if not hook_3s:
        hook_3s = " ".join(tokens[:6])
    hook_text = first_sentence or hook_3s
    hook_tokens = tokenize(hook_text)[:20]
    hook3_tokens = tokenize(hook_3s)[:12]
    hook_low = " ".join(hook_tokens)
    hook3_low = " ".join(hook3_tokens)
    first_tok = hook_tokens[0] if hook_tokens else ""

    has_words = bool(words)
    wps = len(tokens) / duration if duration > 0 else 0.0
    if has_words:
        speech_seconds = 0.0
        for w in words:
            ws, we = float(w.get("start", 0)), float(w.get("end", 0))
            speech_seconds += max(0.0, min(we, duration) - max(ws, 0.0))
        speech_ratio = clamp(speech_seconds / duration, 0.0, 1.0)
    else:
        speech_ratio = 0.0

    # --- хук -----------------------------------------------------------------
    strong_a = any(hook_low.startswith(p) for p in STRONG_A_PREFIXES) or any(hook3_low.startswith(p) for p in STRONG_A_PREFIXES)
    anaphora_start = (first_tok in ANAPHORA_START) and not strong_a and not any(hook_low.startswith(p) for p in NOT_ANAPHORA_PREFIXES)
    question_start = bool(
        first_tok in QUESTION_WORDS
        or re.match(r"^(а что если|что если|а если|можно ли|а вы знали|вы знали|ты знал|вот почему|вот как|стоит ли|правда ли)\b", hook_low)
    )
    hook_starter = bool(first_tok in HOOK_STARTERS or strong_a or question_start
                        or re.match(r"^(а что если|что если|можно ли|вы знали|ты знал|вот почему|вот как)\b", hook_low))
    listicle_start = bool(re.match(r"^(три|два|четыре|пять|шесть|семь|восемь|девять|десять|сто|несколько)\b", hook_low))
    direct_address = bool(re.match(r"^(представь|представьте|вообрази|вообразите|смотри|слушай|знаешь|знаете|помнишь|стоп|запомни|запомните)\b", hook_low))
    hook_question = "?" in hook_text or "?" in hook_3s
    hook_exclaim = "!" in hook_text or "!" in hook_3s
    hook_number = bool(re.search(r"\d", hook_text) or re.search(r"\d", hook_3s)
                       or any(t in NUMBER_WORDS for t in hook_tokens))
    hook_second_person = any(t in SECOND_PERSON for t in hook_tokens[:8] + hook3_tokens[:8])
    hook_curiosity = _stem_hits(hook_tokens, CURIOSITY_STEMS)
    hook_emotion = _stem_hits(hook_tokens, EMOTION_STEMS)
    hook_len = len(hook_tokens)

    h = 28.0
    if not hook_tokens:
        h = 0.0
    else:
        if anaphora_start:
            h -= 16
        if question_start:
            h += 20
        if hook_question:
            h += 12
        if hook_exclaim:
            h += 8
        if hook_number:
            h += 12
        if listicle_start:
            h += 10
        if direct_address:
            h += 14
        if any(t in SECOND_PERSON for t in hook_tokens[:8] + hook3_tokens[:8]) and not direct_address:
            h += 8
        if hook_starter:
            h += 8
        if hook_curiosity:
            h += 10
        if hook_emotion:
            h += 8
        if 3 <= hook_len <= 16:
            h += 8
        elif hook_len > 22:
            h -= 8
    hook_score = clamp(h)

    # --- интрига --------------------------------------------------------------
    q_marks = text.count("?")
    curiosity_hits = _stem_hits(tokens, CURIOSITY_STEMS)
    open_loop = _contains_any(low, ("вот почему", "вот как", "дело в том", "на самом деле", "но есть нюанс", "оказывается", "представь", "если", "что если"))
    promise = any(t in ("расскажу", "покажу", "раскрою", "объясню", "узнаешь", "узнаете", "поймёшь", "поймешь", "поймете") for t in tokens)
    c = 25.0
    c += 14 if q_marks >= 1 else 0
    c += min(12, 4 * max(0, q_marks - 1))
    c += 10 if question_start else 0
    c += min(28, 7 * len(curiosity_hits))
    c += 8 if open_loop else 0
    c += 8 if promise else 0
    c += 6 if re.search(r"\d", text) else 0
    curiosity_score = clamp(c)

    # --- эмоции ---------------------------------------------------------------
    emotion_hits = _stem_hits(tokens, EMOTION_STEMS)
    exclam = text.count("!")
    superlatives = _stem_hits(tokens, SUPERLATIVE_STEMS)
    e = 18.0
    e += min(45, 9 * len(emotion_hits))
    e += min(16, 8 * exclam)
    e += 8 if hook_exclaim else 0
    e += min(12, 6 * len(superlatives))
    emotion_score = clamp(e)

    # --- конкретика -----------------------------------------------------------
    digits = len(re.findall(r"\d+", text))
    num_words = sum(1 for t in tokens if t in NUMBER_WORDS)
    has_percent = "%" in text or "процент" in low
    has_money = any(s in low for s in ("руб", "доллар", "тысяч", "миллион", "миллиард", "$", "€", "₽"))
    spec_stems = _stem_hits(tokens, SPECIFICITY_STEMS)
    s = 22.0
    s += min(30, 10 * digits)
    s += min(18, 6 * num_words)
    s += 10 if has_percent else 0
    s += 10 if has_money else 0
    s += min(12, 6 * len(spec_stems))
    s += 6 if len(tokens) >= 40 else 0
    specificity_score = clamp(s)

    # --- динамика -------------------------------------------------------------
    if wps <= 0.2:
        wps_score = 0.0
    else:
        wps_score = clamp(100.0 - abs(wps - 2.6) * 38.0)
    cov_score = clamp((speech_ratio - 0.35) / 0.5 * 100.0) if has_words else (55.0 if tokens else 0.0)
    silence_ratio = float(audio.get("silence_ratio", 0.0)) if audio else None
    dynamic = float(audio.get("dynamic", 0.0)) if audio else None
    if audio:
        sil_score = clamp(100.0 - max(0.0, silence_ratio - 0.12) / 0.5 * 100.0)
        pacing_score = 0.50 * wps_score + 0.25 * cov_score + 0.25 * sil_score
    else:
        pacing_score = 0.65 * wps_score + 0.35 * cov_score
    pacing_score = clamp(pacing_score)

    # --- самодостаточность ----------------------------------------------------
    last_tok = tokens[-1] if tokens else ""
    ends_complete = bool(text) and text.rstrip().endswith((".", "!", "?", "…"))
    ends_filler = last_tok in END_FILLERS
    sc = 62.0
    if anaphora_start:
        sc -= 28
    if ends_complete:
        sc += 14
    elif ends_filler:
        sc -= 14
    else:
        sc += 2
    if ends_filler:
        sc -= 18
    if hook_starter or question_start:
        sc += 8
    if sents_n >= 2:
        sc += 6
    if not tokens:
        sc = 25.0
    self_contained_score = clamp(sc)

    # --- длина ----------------------------------------------------------------
    lo_span = max(config.CLIP_TARGET - config.CLIP_MIN, 1e-6)
    hi_span = max(config.CLIP_MAX - config.CLIP_TARGET, 1e-6)
    if duration <= config.CLIP_TARGET:
        lf = 100.0 - 30.0 * ((config.CLIP_TARGET - duration) / lo_span) ** 1.4
    else:
        lf = 100.0 - 42.0 * ((duration - config.CLIP_TARGET) / hi_span) ** 1.2
    length_fit_score = clamp(lf)

    factors = {
        "hook": round(hook_score, 1),
        "curiosity": round(curiosity_score, 1),
        "emotion": round(emotion_score, 1),
        "specificity": round(specificity_score, 1),
        "pacing": round(pacing_score, 1),
        "self_contained": round(self_contained_score, 1),
        "length_fit": round(length_fit_score, 1),
    }

    payoff_hits = _contains_any(low, PAYOFF_PATTERNS)
    cta_hits = _contains_any(low, CTA_PATTERNS)

    feats: dict[str, Any] = {
        "duration": round(duration, 3),
        "n_words": len(tokens),
        "n_sentences": sents_n,
        "wps": round(wps, 3),
        "speech_ratio": round(speech_ratio, 3),
        "mean_rms": round(float(audio.get("mean_rms", 0.0)), 5) if audio else 0.0,
        "dynamic": round(dynamic, 4) if dynamic is not None else 0.0,
        "silence_ratio": round(silence_ratio, 4) if silence_ratio is not None else 0.0,
        "has_audio_stats": 1 if audio else 0,
        "q_marks": q_marks,
        "exclamations": exclam,
        "digits": digits,
        "number_words": num_words,
        "curiosity_hits": len(curiosity_hits),
        "emotion_hits": len(emotion_hits),
        "superlatives": len(superlatives),
        "hook_len": hook_len,
        "hook_score": round(hook_score, 1),
        "curiosity_score": round(curiosity_score, 1),
        "emotion_score": round(emotion_score, 1),
        "specificity_score": round(specificity_score, 1),
        "pacing_score": round(pacing_score, 1),
        "self_contained_score": round(self_contained_score, 1),
        "length_fit_score": round(length_fit_score, 1),
        "anaphora_start": int(anaphora_start),
        "question_start": int(question_start),
        "hook_starter": int(hook_starter),
        "listicle_start": int(listicle_start),
        "direct_address": int(direct_address),
        "hook_question": int(hook_question),
        "hook_exclaim": int(hook_exclaim),
        "hook_number": int(hook_number),
        "hook_second_person": int(hook_second_person),
        "ends_complete": int(ends_complete),
        "ends_filler": int(ends_filler),
        "has_percent": int(has_percent),
        "has_money": int(has_money),
        "payoff_hits": len(payoff_hits),
        "cta_hits": len(cta_hits),
        "hook_text": hook_text[:160],
        "hook_3s": hook_3s[:110],
        "factor_scores": factors,
    }
    for k, v in factors.items():
        feats[f"factor_{k}"] = v
    return feats


def heuristic_score(factors: dict[str, float]) -> float:
    total = sum(FACTOR_WEIGHTS[k] * float(factors.get(k, 0.0)) for k in FACTOR_WEIGHTS)
    return round(clamp(total), 1)


def build_reasons(f: dict[str, Any]) -> list[str]:
    """Человекочитаемые объяснения скора: сначала сильные стороны, потом слабые."""
    strengths: list[tuple[float, str]] = []
    weaknesses: list[tuple[float, str]] = []
    factors = f.get("factor_scores", {})
    hook = f.get("hook_text") or ""
    short_hook = " ".join(hook.split()[:5]) + ("…" if len(hook.split()) > 5 else "")

    fs = factors.get("hook", 0)
    if f.get("question_start") or f.get("hook_question"):
        strengths.append((fs, f"Сильный хук: вопрос в начале «{short_hook}»"))
    elif f.get("hook_starter") or f.get("direct_address"):
        strengths.append((fs, f"Хук цепляет с первых слов: «{short_hook}»"))
    elif f.get("hook_number") or f.get("listicle_start"):
        strengths.append((fs, f"Хук с конкретикой/числом: «{short_hook}»"))
    if f.get("anaphora_start"):
        weaknesses.append((70, f"Начало с «{short_hook.split()[0] if short_hook else '…'}» — фрагмент выглядит как продолжение мысли"))
    if hook and not f.get("hook_starter") and not f.get("hook_question") and not f.get("direct_address") and not f.get("listicle_start"):
        weaknesses.append((max(35, 65 - fs * 0.3), "Первые секунды без явного крючка внимания"))

    if factors.get("curiosity", 0) >= 60:
        strengths.append((factors["curiosity"], "Есть интрига/вопрос, который тянет досмотреть"))
    if factors.get("curiosity", 0) < 45:
        weaknesses.append((50, "Мало интриги: нет вопроса или обещания раскрыть тему"))
    if factors.get("emotion", 0) >= 58:
        strengths.append((factors["emotion"], "Заметная эмоциональная окраска"))
    if factors.get("emotion", 0) < 40:
        weaknesses.append((40, "Эмоционально нейтральный текст"))
    if factors.get("specificity", 0) >= 58:
        strengths.append((factors["specificity"], "Много конкретики: цифры/факты/суммы"))
    if factors.get("pacing", 0) >= 68:
        strengths.append((factors["pacing"], f"Хороший темп: {f.get('wps', 0):.1f} слов/сек"))
    if f.get("wps", 0) and f["wps"] < 1.5:
        weaknesses.append((60, f"Слишком медленная речь: {f['wps']:.1f} слов/сек"))
    if f.get("wps", 0) > 3.8:
        weaknesses.append((60, f"Слишком быстрая речь: {f['wps']:.1f} слов/сек"))
    if f.get("silence_ratio", 0) > 0.35:
        weaknesses.append((55, f"Много пауз: {f['silence_ratio'] * 100:.0f}% тишины"))
    if f.get("ends_filler") or not f.get("ends_complete"):
        weaknesses.append((70, "Фраза обрывается — клип не звучит завершённым"))
    if f.get("payoff_hits"):
        strengths.append((55 + 5 * min(3, f["payoff_hits"]), "Есть вывод/пейофф в конце"))
    if f.get("cta_hits"):
        strengths.append((56, "Есть призыв к действию/взаимодействию"))
    if factors.get("length_fit", 0) < 60:
        weaknesses.append((45, f"Длина {f.get('duration', 0):.0f} с далека от оптимальных ~{config.CLIP_TARGET:.0f} с"))
    elif factors.get("length_fit", 0) >= 85:
        strengths.append((50, f"Удобная длина: {f.get('duration', 0):.0f} с"))

    strengths.sort(key=lambda x: -x[0])
    weaknesses.sort(key=lambda x: -x[0])
    reasons = [r for _, r in strengths[:3]] + [r for _, r in weaknesses[:2]]
    if not reasons:
        reasons = ["Нейтральный фрагмент без выраженных преимуществ"]
    # убираем дубли
    out: list[str] = []
    for r in reasons:
        if r not in out:
            out.append(r)
    return out[:6]


def feature_vector(features: dict[str, Any]) -> dict[str, float]:
    """Числовой вектор для ML-ранкера (все числовые верхнеуровневые признаки + факторы)."""
    out: dict[str, float] = {}
    for k, v in (features or {}).items():
        if isinstance(v, bool):
            out[k] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if not (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                out[k] = float(v)
    return out
