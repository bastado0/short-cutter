"""Обучение ранкера виральности на ручной статистике публикаций (одна модель на канал)."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from . import config, db, features as F

ARTIFACT_PATH = config.MODEL_DIR / "ranker.joblib"
_ARTIFACT_CACHE: dict[str, Any] = {"mtime": None, "artifact": None}


def outcome_target(views: int | None, avg_view_pct: float | None,
                   likes: int | None = None, comments: int | None = None,
                   shares: int | None = None) -> float | None:
    """Композитная цель: лог просмотров, взвешенный удержанием и вовлечённостью.

    Статистику нужно снимать в одинаковом чекпоинте (например, через 72 часа после публикации),
    иначе модель учится на разном «времени жизни» клипов.
    """
    if views is None:
        return None
    views = max(0, int(views))
    retention = max(0.0, min(1.5, float(avg_view_pct) / 100.0)) if avg_view_pct is not None else 0.5
    engagement = max(0, int(likes or 0)) + 2 * max(0, int(comments or 0)) + 3 * max(0, int(shares or 0))
    eng_per_1k = engagement / max(views, 1) * 1000.0
    eng_score = min(1.0, math.log1p(eng_per_1k) / math.log1p(100.0)) if eng_per_1k > 0 else 0.0
    return math.log1p(views) * (0.55 + 0.35 * retention + 0.10 * eng_score)


def _dataset() -> list[dict[str, Any]]:
    with db.db() as conn:
        rows = conn.execute(
            "SELECT c.id, c.features, p.views, p.avg_view_pct, p.likes, p.comments, p.shares "
            "FROM candidates c JOIN publications p ON p.candidate_id = c.id "
            "WHERE p.views IS NOT NULL AND c.features IS NOT NULL"
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        feats = db.loads(r["features"], None)
        if not isinstance(feats, dict):
            continue
        target = outcome_target(r["views"], r["avg_view_pct"], r["likes"], r["comments"], r["shares"])
        if target is None:
            continue
        out.append({
            "id": int(r["id"]),
            "vector": F.feature_vector(feats),
            "target": float(target),
            "views": int(r["views"]),
        })
    return out


def n_labeled() -> int:
    with db.db() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM publications p JOIN candidates c ON c.id = p.candidate_id "
            "WHERE p.views IS NOT NULL AND c.features IS NOT NULL"
        ).fetchone()
        return int(row["n"])


def _load_artifact() -> dict[str, Any] | None:
    if not ARTIFACT_PATH.exists():
        return None
    mtime = ARTIFACT_PATH.stat().st_mtime
    if _ARTIFACT_CACHE["mtime"] != mtime or _ARTIFACT_CACHE["artifact"] is None:
        try:
            _ARTIFACT_CACHE["artifact"] = joblib.load(ARTIFACT_PATH)
            _ARTIFACT_CACHE["mtime"] = mtime
        except Exception:
            return None
    return _ARTIFACT_CACHE["artifact"]


def predict_ml_score(features: dict[str, Any]) -> float | None:
    art = _load_artifact()
    if not art:
        return None
    names: list[str] = art.get("feature_names") or []
    if not names:
        return None
    vec = F.feature_vector(features)
    x = np.array([[float(vec.get(n, 0.0)) for n in names]], dtype="float64")
    pred = float(art["model"].predict(x)[0])
    lo, hi = float(art.get("p_lo", 0.0)), float(art.get("p_hi", 1.0))
    if hi - lo < 1e-6:
        return 50.0
    return round(max(0.0, min(100.0, 100.0 * (pred - lo) / (hi - lo))), 1)


def train_ranker() -> dict[str, Any]:
    rows = _dataset()
    if len(rows) < config.MIN_TRAIN_SAMPLES:
        raise RuntimeError(
            f"Недостаточно данных для обучения: {len(rows)} из {config.MIN_TRAIN_SAMPLES} "
            "опубликованных клипов со статистикой."
        )
    names = sorted({k for r in rows for k in r["vector"]})
    X = np.array([[float(r["vector"].get(n, 0.0)) for n in names] for r in rows], dtype="float64")
    y = np.array([r["target"] for r in rows], dtype="float64")

    model = HistGradientBoostingRegressor(
        max_iter=220, learning_rate=0.06, max_depth=3, min_samples_leaf=3,
        l2_regularization=1.0, early_stopping=False, random_state=42,
    )
    cv_spearman: float | None = None
    if len(rows) >= 12:
        try:
            from scipy.stats import spearmanr
            n_splits = min(5, len(rows) // 2)
            preds = cross_val_predict(model, X, y, cv=KFold(n_splits=n_splits, shuffle=True, random_state=42))
            rho = float(spearmanr(y, preds).statistic)
            cv_spearman = round(rho, 3) if not math.isnan(rho) else None
        except Exception:
            cv_spearman = None
    model.fit(X, y)
    train_pred = model.predict(X)
    p_lo, p_hi = np.percentile(train_pred, [5, 95])
    if p_hi - p_lo < 1e-6:
        p_lo, p_hi = float(p_lo - 0.5), float(p_hi + 0.5)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    artifact = {
        "model": model,
        "feature_names": names,
        "p_lo": float(p_lo),
        "p_hi": float(p_hi),
        "n_samples": len(rows),
        "cv_spearman": cv_spearman,
        "trained_at": trained_at,
        "target_mean": float(np.mean(y)),
        "target_std": float(np.std(y)),
        "train_pred_min": float(np.min(train_pred)),
        "train_pred_max": float(np.max(train_pred)),
    }
    config.ensure_dirs()
    joblib.dump(artifact, ARTIFACT_PATH)
    stamp = trained_at.replace(":", "").replace("-", "")[:15]
    backup = config.MODEL_DIR / f"ranker_{stamp}.joblib"
    try:
        joblib.dump(artifact, backup)
    except Exception:
        backup = None
    meta = {
        "n_samples": len(rows), "cv_spearman": cv_spearman, "trained_at": trained_at,
        "n_features": len(names), "target_mean": artifact["target_mean"],
        "target_std": artifact["target_std"], "backup": backup.name if backup else None,
    }
    with db.db() as conn:
        conn.execute("UPDATE ranker_runs SET active=0")
        conn.execute(
            "INSERT INTO ranker_runs(path, trained_at, n_samples, cv_spearman, meta, active) VALUES(?,?,?,?,?,1)",
            (ARTIFACT_PATH.name, trained_at, len(rows), cv_spearman, json.dumps(meta, ensure_ascii=False)),
        )
    _ARTIFACT_CACHE["mtime"] = None
    _ARTIFACT_CACHE["artifact"] = None
    try:
        from . import pipeline
        pipeline.rescore_open_candidates()
    except Exception:
        pass
    return meta


def ranker_info() -> dict[str, Any]:
    n = n_labeled()
    with db.db() as conn:
        row = conn.execute("SELECT * FROM ranker_runs WHERE active=1 ORDER BY id DESC LIMIT 1").fetchone()
    art = _load_artifact()
    info: dict[str, Any] = {
        "n_labeled": n,
        "min_required": config.MIN_TRAIN_SAMPLES,
        "active": bool(art) and row is not None,
        "n_samples": None,
        "cv_spearman": None,
        "trained_at": None,
        "n_features": None,
        "blend": config.RANKER_BLEND,
    }
    if art:
        info.update({
            "n_samples": art.get("n_samples"),
            "cv_spearman": art.get("cv_spearman"),
            "trained_at": art.get("trained_at"),
            "n_features": len(art.get("feature_names") or []),
        })
    return info


def publication_outcomes() -> dict[int, dict[str, Any]]:
    """Перцентиль фактического результата каждой публикации среди всех публикаций канала."""
    with db.db() as conn:
        rows = conn.execute(
            "SELECT candidate_id, views, avg_view_pct, likes, comments, shares FROM publications "
            "WHERE views IS NOT NULL"
        ).fetchall()
    scored: list[tuple[int, float]] = []
    for r in rows:
        t = outcome_target(r["views"], r["avg_view_pct"], r["likes"], r["comments"], r["shares"])
        if t is not None:
            scored.append((int(r["candidate_id"]), t))
    out: dict[int, dict[str, Any]] = {}
    n = len(scored)
    for cid, t in scored:
        less = sum(1 for _, x in scored if x < t - 1e-9)
        equal = sum(1 for _, x in scored if abs(x - t) <= 1e-9)
        percentile = round(100.0 * (less + 0.5 * equal) / n, 1) if n else None
        out[cid] = {"target": round(t, 3), "percentile": percentile, "n": n}
    return out
