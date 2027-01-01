"""Whisper через ONNX Runtime (DirectML для AMD/Intel GPU, CPU как запасной путь).

Модели — ONNX-экспорты с Hugging Face (onnx-community / Xenova), формат int8:
data/models/whisper/onnx-<model>/ с файлами config.json, generation_config.json,
tokenizer.json, preprocessor_config.json и onnx/encoder_model_int8.onnx +
onnx/decoder_model_merged_int8.onnx (или *_quantized.onnx).
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import config, engines

ProgressCb = Callable[[str, float | None], None]

MODEL_REPOS: dict[str, tuple[str, ...]] = {
    "tiny": ("onnx-community/whisper-tiny",),
    "tiny.en": ("onnx-community/whisper-tiny.en",),
    "base": ("onnx-community/whisper-base",),
    "base.en": ("onnx-community/whisper-base.en",),
    "small": ("onnx-community/whisper-small",),
    "small.en": ("onnx-community/whisper-small.en",),
    "medium": ("Xenova/whisper-medium",),
    "large-v3": ("Xenova/whisper-large-v3",),
    "large-v3-turbo": ("onnx-community/whisper-large-v3-turbo",),
    "turbo": ("onnx-community/whisper-large-v3-turbo",),
}

ONNX_MODEL_SIZES = {
    "tiny": "≈40 МБ", "tiny.en": "≈40 МБ",
    "base": "≈75 МБ", "base.en": "≈75 МБ",
    "small": "≈240 МБ", "small.en": "≈240 МБ",
    "medium": "≈740 МБ",
    "large-v3": "≈1.2 ГБ", "large-v3-turbo": "≈1.05 ГБ", "turbo": "≈1.05 ГБ",
}

_META_FILES = ("config.json", "generation_config.json", "tokenizer.json",
               "tokenizer_config.json", "preprocessor_config.json")
_ONNX_FILES: tuple[tuple[str, ...], tuple[str, ...]] = (
    ("onnx/encoder_model_int8.onnx", "onnx/encoder_model_quantized.onnx", "onnx/encoder_model.onnx"),
    ("onnx/decoder_model_merged_int8.onnx", "onnx/decoder_model_merged_quantized.onnx",
     "onnx/decoder_model_merged.onnx"),
)

_MIRROR_URL = "https://www.modelscope.cn/models/{repo}/resolve/master/{name}"
_HF_URL = "https://huggingface.co/{repo}/resolve/main/{name}"
_HF_MIRROR_URL = "https://hf-mirror.com/{repo}/resolve/main/{name}"


def _model_key(model_name: str) -> str:
    return (model_name or "").strip()


def repo_candidates(model_name: str) -> tuple[str, ...]:
    key = _model_key(model_name)
    if key in MODEL_REPOS:
        return MODEL_REPOS[key]
    if key.startswith("onnx-community/") or "/" in key:
        return (key,)
    return (f"onnx-community/whisper-{key}", f"Xenova/whisper-{key}")


def local_model_dir(model_name: str) -> Path:
    return config.MODEL_DIR / "whisper" / f"onnx-{_model_key(model_name)}"


def _find_file(base: Path, variants: tuple[str, ...]) -> Path | None:
    for rel in variants:
        p = base / rel
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def model_files(base: Path | None = None, model_name: str = "") -> dict[str, Path | None]:
    """Находит скачанные файлы модели: encoder, decoder, tokenizer, config."""
    base = base or local_model_dir(model_name)
    return {
        "dir": base,
        "encoder": _find_file(base, _ONNX_FILES[0]),
        "decoder": _find_file(base, _ONNX_FILES[1]),
        "tokenizer": _find_file(base, ("tokenizer.json",)),
        "config": _find_file(base, ("config.json",)),
        "generation_config": _find_file(base, ("generation_config.json",)),
        "preprocessor_config": _find_file(base, ("preprocessor_config.json",)),
    }


def is_model_ready(model_name: str) -> bool:
    files = model_files(model_name=model_name)
    return all(files[k] is not None for k in ("encoder", "decoder", "tokenizer", "config"))


def model_status(model_name: str) -> dict[str, Any]:
    """Статус ONNX-модели для депс-диалога/настроек."""
    key = _model_key(model_name) or "medium"
    local = local_model_dir(key)
    ready = is_model_ready(key)
    return {
        "ok": ready,
        "model": key,
        "path": str(local),
        "size_text": ONNX_MODEL_SIZES.get(key, ""),
        "error": None if ready else f"ONNX-модель Whisper «{key}» не скачана.",
    }


def _download_file(url: str, dest: Path, progress: Callable[[int, int], None] | None = None) -> bool:
    tmp = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "shorts-cutter/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
            if total and done != total:
                raise RuntimeError(f"загрузка прервана: {done} из {total} байт")
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        if exc.code == 404:
            return False
        raise RuntimeError(f"HTTP {exc.code} ({url})") from exc
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    return True


def download_model(model_name: str, progress: ProgressCb | None = None,
                   sources: tuple[str, ...] = ("modelscope", "huggingface", "hf-mirror")) -> Path:
    """Скачивает ONNX-модель Whisper (сначала зеркало ModelScope, затем HF)."""
    key = _model_key(model_name)
    if not key:
        raise RuntimeError("Не задано имя модели Whisper.")
    target = local_model_dir(key)
    repos = repo_candidates(key)

    def report(msg: str, pct: float | None = None) -> None:
        if progress:
            progress(msg, pct)

    errors: list[str] = []
    for source in sources:
        title = {"modelscope": "зеркало ModelScope", "huggingface": "Hugging Face",
                 "hf-mirror": "зеркало hf-mirror"}.get(source, source)
        for repo in repos:
            tpl = {"modelscope": _MIRROR_URL, "huggingface": _HF_URL, "hf-mirror": _HF_MIRROR_URL}.get(source, _HF_URL)
            try:
                report(f"Скачиваю ONNX-модель Whisper «{key}» ({title})…", 0)
                _download_model_from(repo, tpl, target, key, title, report)
                if is_model_ready(key):
                    report("ONNX-модель Whisper скачана", 100)
                    return target
                errors.append(f"{title}/{repo}: файлы модели неполные")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{title}/{repo}: {exc}")
                report(f"Не удалось скачать с {title}: {exc}", None)
    raise RuntimeError("Не удалось скачать ONNX-модель Whisper «" + key + "»:\n" + "\n".join(errors))


def _download_model_from(repo: str, tpl: str, target: Path, model: str, title: str,
                         report: Callable[[str, float | None], None]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in _META_FILES:
        dest = target / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = tpl.format(repo=repo, name=name)
        done: list[tuple[float, int | None]] = []

        def on_bytes(n: int, total: int, _name: str = name) -> None:
            pct = (100.0 * n / total) if total else None
            ipct = int(pct) if pct is not None else None
            if done and done[-1][1] == ipct and not (total and n >= total):
                return
            done.append((0.0, ipct))
            report(f"Скачиваю ONNX-модель Whisper «{model}» ({title}): {_name}", pct)

        ok = _download_file(url, dest, on_bytes)
        if not ok and name in ("config.json", "tokenizer.json"):
            raise RuntimeError(f"не найден {name}")
    for variants in _ONNX_FILES:
        if _find_file(target, variants) is not None:
            continue
        last_err: Exception | None = None
        for rel in variants:
            dest = target / rel
            url = tpl.format(repo=repo, name=rel)

            def on_bytes2(n: int, total: int, _rel: str = rel) -> None:
                pct = (100.0 * n / total) if total else None
                report(f"Скачиваю ONNX-модель Whisper «{model}» ({title}): {_rel.split('/')[-1]}", pct)

            try:
                if _download_file(url, dest, on_bytes2):
                    break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                dest.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"не удалось скачать {variants[0]}" + (f": {last_err}" if last_err else ""))


# ---------------------------------------------------------------------------
# Аудио → log-mel (как WhisperFeatureExtractor: 16 кГц, 80 мел, окно 400/шаг 160)
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
N_MELS = 80
CHUNK_SAMPLES = 30 * SAMPLE_RATE  # 480000


def _hz_to_mel(f: Any) -> Any:
    import numpy as np

    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    mels = f / f_sp
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz(m: Any) -> Any:
    import numpy as np

    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def _mel_filterbank() -> Any:
    """Фильтрбанк Whisper (80 мел, slaney, 0–8000 Гц) — тот же, что в mel_filters.npz."""
    import numpy as np

    fftfreqs = np.linspace(0.0, SAMPLE_RATE / 2.0, 1 + N_FFT // 2)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(SAMPLE_RATE / 2.0), N_MELS + 2)
    freqs = _mel_to_hz(mel_pts)
    fdiff = np.diff(freqs)
    ramps = freqs[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (freqs[2:N_MELS + 2] - freqs[:N_MELS])
    return (weights * enorm[:, None]).astype(np.float32)


_MEL_CACHE: Any = None


def _get_mel_filters() -> Any:
    global _MEL_CACHE
    if _MEL_CACHE is None:
        _MEL_CACHE = _mel_filterbank()
    return _MEL_CACHE


def log_mel(samples: Any) -> Any:
    """float32 mono 16 кГц (любой длины) → log-mel [80, 3000] для одного 30-секундного окна."""
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size < CHUNK_SAMPLES:
        audio = np.pad(audio, (0, CHUNK_SAMPLES - audio.size))
    else:
        audio = audio[:CHUNK_SAMPLES]
    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)  # periodic hann — как torch.hann_window
    padded = np.pad(audio, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + (padded.size - N_FFT) // HOP  # 3001
    idx = np.arange(N_FFT)[None, :] + (HOP * np.arange(n_frames))[:, None]
    frames = padded[idx] * window
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    mag = (np.abs(spec) ** 2).astype(np.float32).T[:, :-1]  # power spectrum [201, 3000], как в WhisperFeatureExtractor
    mel = _get_mel_filters() @ mag
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Инференс ONNX Runtime: encoder + merged decoder с KV-кешем
# ---------------------------------------------------------------------------
def available_providers() -> list[str]:
    try:
        engines.activate("directml")  # в exe-режиме onnxruntime-directml лежит в data/engines/directml
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


def choose_providers(prefer: str | None = None) -> list[str]:
    """DmlExecutionProvider для AMD/Intel GPU при наличии, иначе CPU."""
    avail = available_providers()
    want = (prefer or config.WHISPER_DEVICE or "auto").strip().lower()
    if want in ("directml", "dml", "auto") and "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _log_softmax(x: Any) -> Any:
    import numpy as np

    m = float(np.max(x))
    e = np.exp(x - m)
    return (x - m) - float(np.log(e.sum()))


class OnnxWhisperModel:
    """Загруженные ONNX-сессии Whisper и жадное декодирование с таймстемпами."""

    def __init__(self, model_name: str, providers: list[str] | None = None):
        engines.activate("directml")  # каталог движка (onnxruntime, tokenizers) в sys.path
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_name = model_name
        self.dir = local_model_dir(model_name)
        files = model_files(self.dir)
        for key in ("encoder", "decoder", "tokenizer", "config"):
            if files[key] is None:
                raise RuntimeError(f"ONNX-модель Whisper «{model_name}» неполная: нет {key}")
        self.providers = providers or choose_providers()
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, config.performance_threads())
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.encoder = ort.InferenceSession(str(files["encoder"]), so, providers=self.providers)
        self.decoder = ort.InferenceSession(str(files["decoder"]), so, providers=self.providers)
        self.cfg = json.loads(files["config"].read_text(encoding="utf-8"))
        self.gen = json.loads(files["generation_config"].read_text(encoding="utf-8")) if files["generation_config"] else {}
        self.tokenizer = Tokenizer.from_file(str(files["tokenizer"]))
        # в tokenizers 0.2x это методы, в 1.x их убрали — паддинг/трункация там по умолчанию выключены
        for _name in ("no_padding", "no_truncation"):
            _fn = getattr(self.tokenizer, _name, None)
            if callable(_fn):
                try:
                    _fn()
                except Exception:  # noqa: BLE001
                    pass
        self.n_layers = int(self.cfg.get("decoder_layers", 12))
        self.n_heads = int(self.cfg.get("decoder_attention_heads", 12))
        self.head_dim = int(self.cfg.get("d_model", 768)) // max(1, self.n_heads)
        self.eos = int(self.gen.get("eos_token_id", 50257))
        self.sot = int(self.gen.get("decoder_start_token_id", 50258))
        self.no_ts = int(self.gen.get("no_timestamps_token_id", 50363))
        self.ts_begin = self.no_ts + 1
        self.task_transcribe = int((self.gen.get("task_to_id") or {}).get("transcribe", 50359))
        self.lang_to_id: dict[str, int] = dict(self.gen.get("lang_to_id") or {})
        self.suppress = [int(t) for t in (self.gen.get("suppress_tokens") or [])
                         if int(t) < self.ts_begin and int(t) != self.eos]
        self.begin_suppress = [int(t) for t in (self.gen.get("begin_suppress_tokens") or [])
                               if int(t) < self.ts_begin and int(t) != self.eos]
        self.max_initial_ts_index = int(self.gen.get("max_initial_timestamp_index", 50))
        self._dec_out_names = [o.name for o in self.decoder.get_outputs()]
        self._dummy_past: dict[str, Any] | None = None
        self._special_mask: set[int] = set(range(self.eos + 1, self.ts_begin)) - {self.no_ts}

    # -- служебное ---------------------------------------------------------
    def _past_zero(self) -> dict[str, Any]:
        import numpy as np

        if self._dummy_past is None:
            past: dict[str, Any] = {}
            for i in range(self.n_layers):
                for kind in ("decoder", "encoder"):
                    for kv in ("key", "value"):
                        past[f"past_key_values.{i}.{kind}.{kv}"] = np.zeros(
                            (1, self.n_heads, 0, self.head_dim), dtype=np.float32)
            self._dummy_past = past
        return self._dummy_past

    def _present_to_past(self, outputs: list[Any], base: dict[str, Any]) -> dict[str, Any]:
        """Обновляет KV-кеш: decoder-ключи берём из present, encoder (cross-attn) — только из первого прохода.

        В ветке use_cache_branch=True ONNX-граф отдаёт present.*.encoder.* пустыми заглушками,
        поэтому cross-attention ключи из начального прохода нужно сохранять.
        """
        past: dict[str, Any] = dict(base)
        for name, val in zip(self._dec_out_names, outputs):
            if not name.startswith("present."):
                continue
            key = "past_key_values." + name[len("present."):]
            if ".decoder." in name or (".encoder." in name and getattr(val, "size", 0) > 0):
                past[key] = val
        return past

    def encode(self, features: Any) -> Any:
        return self.encoder.run(None, {"input_features": features.astype("float32", copy=False)})[0]

    def _run_prompt(self, hidden: Any, prompt: list[int]) -> tuple[Any, dict[str, Any]]:
        import numpy as np

        feeds: dict[str, Any] = {
            "input_ids": np.array([prompt], dtype=np.int64),
            "encoder_hidden_states": hidden,
            "use_cache_branch": np.array([False]),
        }
        feeds.update(self._past_zero())
        outs = self.decoder.run(None, feeds)
        return outs[0][0, -1].astype(np.float64), self._present_to_past(outs, self._past_zero())

    def _step(self, hidden: Any, token: int, past: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        import numpy as np

        feeds: dict[str, Any] = {
            "input_ids": np.array([[token]], dtype=np.int64),
            "encoder_hidden_states": hidden,
            "use_cache_branch": np.array([True]),
        }
        feeds.update(past)
        outs = self.decoder.run(None, feeds)
        return outs[0][0, -1].astype(np.float64), self._present_to_past(outs, past)

    def detect_language(self, hidden: Any) -> tuple[str | None, float | None]:
        import numpy as np

        if not self.lang_to_id:
            return None, None
        logits, _ = self._run_prompt(hidden, [self.sot])
        names = list(self.lang_to_id.keys())
        ids = [int(self.lang_to_id[n]) for n in names]
        arr = np.array([logits[i] for i in ids], dtype=np.float64)
        lp = _log_softmax(arr)
        best = int(arr.argmax())
        return names[best].strip("<|>"), float(np.exp(lp[best]))

    def _next_token(self, raw_logits: Any, generated: list[int]) -> int:
        """Жадный выбор токена с правилами таймстемпов Whisper (пары <|t|>, без <|notimestamps|>)."""
        import numpy as np

        logits = np.array(raw_logits, dtype=np.float64, copy=True)
        if self.suppress:
            logits[self.suppress] = -np.inf
        if not generated and self.begin_suppress:
            logits[self.begin_suppress] = -np.inf
        if self._special_mask:
            logits[list(self._special_mask)] = -np.inf
        logits[self.no_ts] = -np.inf
        logits[self.ts_begin + 1501:] = -np.inf
        last_was_ts = len(generated) >= 1 and generated[-1] >= self.ts_begin
        penult_was_ts = len(generated) < 2 or generated[-2] >= self.ts_begin
        if last_was_ts:
            if penult_was_ts:  # открывающий таймстемп → дальше только текст
                logits[self.ts_begin:] = -np.inf
            else:  # после текста — закрывающий таймстемп (или EOS)
                logits[:self.eos] = -np.inf
        ts_seen = [t for t in generated if t >= self.ts_begin]
        if ts_seen:  # таймстемпы не должны убывать
            logits[self.ts_begin:max(ts_seen)] = -np.inf
        if not generated:
            # первый токен — обязательно таймстемп, и не дальше max_initial_timestamp (~1 c)
            logits[:self.ts_begin] = -np.inf
            logits[self.ts_begin + self.max_initial_ts_index + 1:] = -np.inf
        else:
            probs = np.exp(_log_softmax(logits))
            text_mass = float(probs[:self.ts_begin].sum())
            if text_mass < 0.5:  # модель хочет таймстемп — запрещаем текст
                logits[:self.ts_begin] = -np.inf
            else:  # копим текст — запрещаем таймстемпы
                logits[self.ts_begin:] = -np.inf
        return int(np.argmax(logits))

    def decode_window(self, hidden: Any, audio_dur: float, language: str | None = None,
                      lang_prob: float | None = None) -> tuple[list[tuple[float, float, list[int]]], str | None, float | None]:
        """Жадное декодирование одного 30-секундного окна → [(start, end, token_ids)]."""
        lang_code = (language or "").strip().lower() or None
        if self.lang_to_id:
            if lang_code and f"<|{lang_code}|>" in self.lang_to_id:
                if lang_prob is None:
                    lang_prob = 1.0
            else:
                lang_code, lang_prob = self.detect_language(hidden)
            prompt = [self.sot, int(self.lang_to_id[f"<|{lang_code}|>"]), self.task_transcribe]
        else:
            lang_code, lang_prob = lang_code or "en", lang_prob if lang_prob is not None else 1.0
            prompt = [self.sot]
        logits, past = self._run_prompt(hidden, prompt)
        generated: list[int] = []
        segments: list[tuple[float, float, list[int]]] = []
        open_ts: float | None = None
        cur_tokens: list[int] = []
        limit = min(30.0, max(0.02, audio_dur))
        for _ in range(440):
            tok = self._next_token(logits, generated)
            generated.append(tok)
            if tok == self.eos:
                break
            if tok >= self.ts_begin:
                t = (tok - self.ts_begin) * 0.02
                if t > limit + 0.4:
                    break
                if open_ts is None:
                    open_ts = t
                    cur_tokens = []
                else:
                    end_t = max(t, open_ts + 0.02)
                    segments.append((open_ts, min(end_t, max(limit, open_ts + 0.02)), cur_tokens))
                    open_ts, cur_tokens = None, []
                if t >= limit + 0.4:
                    break
            else:
                cur_tokens.append(tok)
            logits, past = self._step(hidden, tok, past)
        if open_ts is not None and cur_tokens:
            segments.append((open_ts, max(open_ts + 0.02, limit), cur_tokens))
        return segments, lang_code, lang_prob

    @staticmethod
    def _split_words(text: str, start: float, end: float) -> list[dict[str, Any]]:
        """Пословные таймстемпы: текст сегмента распределяется по длительности пропорционально длине слов."""
        words = [w for w in text.split() if w]
        if not words:
            return []
        dur = max(0.05, end - start)
        weights = [len(w) + 1.0 for w in words]
        total = sum(weights)
        out: list[dict[str, Any]] = []
        t = start
        for w, wt in zip(words, weights):
            d = max(0.02, dur * wt / total)
            w_end = min(end, t + d)
            out.append({"start": round(t, 3), "end": round(max(t + 0.02, w_end), 3), "word": w})
            t += d
        return out

    def transcribe(self, audio: Any, language: str | None = None,
                   progress: Callable[[str, float | None], None] | None = None) -> dict[str, Any]:
        """Аудио float32 mono 16 кГц → {'words', 'segments', 'language', 'language_probability', 'duration'}."""
        import numpy as np

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        total_dur = float(arr.size) / SAMPLE_RATE
        n_windows = max(1, int(np.ceil(total_dur / 30.0)))
        lang_out: str | None = (language or "").strip().lower() or None
        lang_prob: float | None = None
        all_words: list[dict[str, Any]] = []
        all_segs: list[dict[str, Any]] = []
        for w in range(n_windows):
            offset = w * 30.0
            if offset >= total_dur:
                break
            if progress:
                progress(f"Whisper (ONNX): часть {w + 1}/{n_windows}", 100.0 * w / n_windows)
            i0 = int(offset * SAMPLE_RATE)
            chunk = arr[i0:i0 + CHUNK_SAMPLES]
            dur = min(30.0, total_dur - offset)
            if float(np.abs(chunk).max(initial=0.0)) < 1e-4:
                continue  # тишина
            hidden = self.encode(log_mel(chunk)[None, :, :])
            raw_segs, lang_detected, lp = self.decode_window(
                hidden, dur, language=lang_out if w > 0 else lang_out, lang_prob=lang_prob if w > 0 else None)
            if lang_out is None:
                lang_out = lang_detected
            if lang_prob is None:
                lang_prob = lp
            for st, en, tok_ids in raw_segs:
                text = " ".join(self.tokenizer.decode(tok_ids, skip_special_tokens=True).split())
                if not text:
                    continue
                st_abs = round(offset + float(st), 3)
                en_abs = round(min(total_dur, offset + float(en)), 3)
                if en_abs <= st_abs:
                    en_abs = round(min(total_dur, st_abs + 0.05), 3)
                seg_words = self._split_words(text, st_abs, en_abs)
                for item in seg_words:
                    all_words.append({"start": item["start"], "end": item["end"], "word": item["word"]})
                all_segs.append({"start": st_abs, "end": en_abs, "text": text, "words": seg_words})
        return {
            "words": all_words,
            "segments": all_segs,
            "language": lang_out,
            "language_probability": round(float(lang_prob), 3) if lang_prob is not None else None,
            "duration": round(total_dur, 2),
        }


# ---------------------------------------------------------------------------
# Кеш моделей и точка входа (как у transcribe.transcribe)
# ---------------------------------------------------------------------------
_CACHE: dict[tuple[str, tuple[str, ...], int], "OnnxWhisperModel"] = {}
_ACTIVE: dict[str, Any] = {}


def load_model(model_name: str | None = None, prefer: str | None = None) -> tuple["OnnxWhisperModel", dict[str, str]]:
    name = (model_name or config.WHISPER_MODEL or "medium").strip()
    providers = choose_providers(prefer)
    threads = max(1, config.performance_threads())
    key = (name, tuple(providers), threads)
    if key in _CACHE:
        model = _CACHE[key]
    else:
        model = OnnxWhisperModel(name, providers=providers)
        _CACHE[key] = model
    dev = "directml" if providers and providers[0] == "DmlExecutionProvider" else "cpu"
    info = {"model": name, "device": dev, "compute_type": "int8"}
    _ACTIVE.update(info)
    return model, info


def clear_cache() -> None:
    _CACHE.clear()
    _ACTIVE.clear()


def transcribe_audio(audio: Any, progress: Callable[[str, float | None], None] | None = None,
                     model_name: str | None = None, prefer: str | None = None) -> dict[str, Any]:
    """Полный путь: загрузка/кеш модели ONNX и распознавание готового массива 16 кГц."""
    model, backend = load_model(model_name=model_name, prefer=prefer)
    res = model.transcribe(audio, language=config.whisper_language(), progress=progress)
    res["backend"] = {"model": backend["model"], "device": backend["device"], "compute_type": backend["compute_type"]}
    return res
