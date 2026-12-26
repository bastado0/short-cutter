"""Итоговая оценка: эвристика + (опционально) LLM + (опционально) обученный ранкер."""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Any

from . import config, features as F

LLM_WEIGHTS = {"hook": 0.34, "curiosity": 0.24, "emotion": 0.18, "clarity": 0.12, "payoff": 0.12}


def _llm_request(text: str, duration: float) -> dict[str, Any] | None:
    if not config.LLM_API_KEY:
        return None
    prompt = (
        "Ты — редактор YouTube Shorts. Оцени фрагмент по шкале 0–100 по критериям:\n"
        "hook — сила первых 3 секунд (вопрос, интрига, эмоция, цифра, обращение к зрителю);\n"
        "curiosity — желание досмотреть до конца;\n"
        "emotion — эмоциональная окраска (удивление, страх, смех, азарт);\n"
        "clarity — понятность и конкретность без контекста;\n"
        "payoff — есть ли завершённая мысль/вывод/пейофф.\n"
        f"Длительность фрагмента: {duration:.1f} с.\n"
        'Ответь строго JSON: {"hook": 0, "curiosity": 0, "emotion": 0, "clarity": 0, "payoff": 0, '
        '"strength": "коротко сильная сторона", "weakness": "коротко слабая сторона"}.\n\n'
        "Текст фрагмента:\n" + text[:4000]
    )
    payload = {
        "model": config.LLM_MODEL,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "Ты оцениваешь вирусный потенциал коротких видео. Отвечай только валидным JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        config.LLM_BASE_URL.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {config.LLM_API_KEY}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.MULTILINE).strip()
        parsed = json.loads(content)
        out: dict[str, Any] = {}
        for k in ("hook", "curiosity", "emotion", "clarity", "payoff"):
            out[k] = float(max(0.0, min(100.0, float(parsed.get(k, 0)))))
        out["strength"] = str(parsed.get("strength", ""))[:160]
        out["weakness"] = str(parsed.get("weakness", ""))[:160]
        return out
    except Exception:
        return None


def apply_llm(text: str, duration: float, factor_scores: dict[str, float],
              use_llm: bool = True) -> dict[str, Any]:
    """Возвращает {'factors', 'llm_score', 'llm', 'reasons_extra'}. Без ключа — no-op."""
    result: dict[str, Any] = {"factors": dict(factor_scores), "llm_score": None, "llm": None, "reasons_extra": []}
    if not use_llm:
        return result
    llm = _llm_request(text, duration)
    if not llm:
        return result
    factors = dict(factor_scores)
    mapping = {"hook": "hook", "curiosity": "curiosity", "emotion": "emotion", "clarity": "specificity", "payoff": "self_contained"}
    for lk, fk in mapping.items():
        factors[fk] = round(0.5 * float(factors.get(fk, 0.0)) + 0.5 * llm[lk], 1)
    llm_overall = round(sum(LLM_WEIGHTS[k] * llm[k] for k in LLM_WEIGHTS), 1)
    result.update({"factors": factors, "llm_score": llm_overall, "llm": llm})
    if llm.get("strength"):
        result["reasons_extra"].append("LLM: " + llm["strength"])
    if llm.get("weakness"):
        result["reasons_extra"].append("LLM: " + llm["weakness"])
    return result


def blend_with_ranker(heuristic_score: float, features: dict[str, Any]) -> tuple[float, float | None, str]:
    """Подмешивает ML-ранкер, если активная модель есть. -> (score, ml_score, source)."""
    try:
        from . import ranker
        ml = ranker.predict_ml_score(features)
    except Exception:
        ml = None
    if ml is None:
        return round(heuristic_score, 1), None, "heuristic"
    w = max(0.0, min(1.0, config.RANKER_BLEND))
    score = round((1.0 - w) * heuristic_score + w * ml, 1)
    return score, round(ml, 1), "heuristic+ml"


def full_score(text: str, words: list[dict[str, Any]], duration: float,
               audio: dict[str, float] | None, use_llm: bool = True) -> dict[str, Any]:
    """Считает признаки и итоговый скор «с нуля» (для CLI/повторного скоринга)."""
    feats = F.extract_features(text, words, duration, audio)
    llm_res = apply_llm(text, duration, feats["factor_scores"], use_llm=use_llm)
    factors = llm_res["factors"]
    heur_final = F.heuristic_score(factors)
    score, ml, source = blend_with_ranker(heur_final, feats)
    reasons = F.build_reasons({**feats, "factor_scores": factors}) + llm_res["reasons_extra"]
    return {
        "features": feats,
        "factors": factors,
        "reasons": reasons,
        "heuristic_score": heur_final,
        "ml_score": ml,
        "llm_score": llm_res["llm_score"],
        "score": score,
        "source": source,
    }
