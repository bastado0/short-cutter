/* Shorts Cutter — ручной ревью-интерфейс (vanilla JS, без сборки). */
"use strict";

const state = {
  data: null,
  section: "review",
  filter: "all",
  search: "",
  sort: "score",
  seenJobs: new Set(),
  initialized: false,
  activeWas: 0,
  toastTimer: null,
  uploadBusy: false,
  savingId: null,
  modalResolve: null,
  deps: null,
  depsLastError: null,
  depsPendingCheck: false,
  depsPendingError: null,
  settings: null,
  settingsDirty: false,
  settingsSaving: false,
  subsEdit: null,
};

const FACTOR_LABELS = {
  hook: "Хук",
  curiosity: "Интрига",
  emotion: "Эмоции",
  specificity: "Конкретика",
  pacing: "Динамика",
  self_contained: "Самодостаточность",
  length_fit: "Длина",
};
const FACTOR_ORDER = ["hook", "curiosity", "emotion", "specificity", "pacing", "self_contained", "length_fit"];

const STATUS_LABELS = {
  candidate: "Новый",
  approved: "Одобрен",
  rejected: "Отклонён",
  exported: "Экспортирован",
  published: "Опубликован",
};
const SOURCE_STATUS_LABELS = {
  queued: "в очереди",
  processing: "анализируется",
  ready: "готов",
  error: "ошибка",
};
const RENDER_MODE_LABELS = { crop: "активный кроп по лицу", blur: "размытый фон", fit: "вписывание" };
const DEPS_LABELS = {
  ffmpeg: "ffmpeg + ffprobe",
  whisper: "Whisper",
  whisper_cuda: "Whisper для NVIDIA (CUDA)",
  whisper_directml: "Whisper для AMD (DirectML)",
  whisper_cpu: "Whisper (CPU)",
};
const PERFORMANCE_LABELS = { background: "фоновый", maximum: "максимальный" };
const DEVICE_LABELS = { auto: "авто", cuda: "CUDA", directml: "DirectML (AMD)", cpu: "CPU" };

const $ = (sel, root = document) => root.querySelector(sel);

/* Настольное окно (pywebview + WebView2): window.pywebview.api появляется к моменту события pywebviewready. */
const desktop = {
  api() {
    return (window.pywebview && window.pywebview.api) || null;
  },
  get active() {
    return !!this.api();
  },
};

function markDesktop() {
  if (!desktop.active) return;
  if (document.documentElement.classList.contains("in-desktop")) return;
  document.documentElement.classList.add("in-desktop");
  const dzTitle = $("#dropzone .dz-title");
  if (dzTitle) dzTitle.textContent = "Перетащите видео или ссылку сюда или нажмите, чтобы выбрать файл";
}

window.addEventListener("pywebviewready", markDesktop);

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function extractUrl(text) {
  const raw = String(text || "");
  for (const line of raw.split(/\r?\n/)) {
    const s = line.trim();
    if (!s || s.startsWith("#")) continue;
    const m = s.match(/https?:\/\/[^\s<>"']+/i);
    if (m) return m[0].replace(/[.,;:!?)\]}>'"»…]+$/u, "");
  }
  return "";
}

function fmtTime(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  const m = Math.floor(s / 60);
  return `${m}:${String(s % 60).padStart(2, "0")}`;
}

function fmtDur(sec) {
  const s = Math.round(Number(sec) || 0);
  if (s >= 60) return `${Math.floor(s / 60)} мин ${s % 60} с`;
  return `${s} с`;
}

function fmtBytes(n) {
  if (n == null || !Number.isFinite(Number(n))) return "—";
  let v = Math.max(0, Number(n));
  const units = ["Б", "КБ", "МБ", "ГБ"];
  let i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return `${i === 0 || v >= 10 ? Math.round(v) : v.toFixed(1)} ${units[i]}`;
}

function defaultProjectFilename(src) {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  const stamp = `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
  const stem = String(src?.filename || "").replace(/\.[^.]+$/, "")
    .replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 24) || "project";
  return `shorts_project_s${src?.id ?? 0}_${stem}_${stamp}.zip`;
}

function todayISO() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

function truncate(text, n) {
  const s = String(text || "");
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

function toast(message, kind = "", ms = 4500) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = message;
  el.className = `toast show ${kind}`;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { el.className = "toast"; }, ms);
}

async function api(url, options = {}) {
  const opts = { ...options, headers: { ...(options.headers || {}) } };
  if (opts.body && typeof opts.body !== "string" && !(opts.body instanceof FormData)) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.body);
  }
  const res = await fetch(url, opts);
  let data = null;
  try { data = await res.json(); } catch (_) { /* not json */ }
  if (!res.ok) {
    let detail = data && (data.detail || data.message);
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    const err = new Error(typeof detail === "string" && detail ? detail : `Ошибка сервера (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

/* Подтверждение в нативном окне WebView2 постоянных действий.
   Без checkLabel возвращает boolean; с checkLabel — {ok, checked}. */
function confirmDialog({ title, text, okLabel = "Удалить", danger = true, checkLabel = null, checkChecked = false }) {
  const modal = $("#modal");
  if (!modal) {
    const ok = window.confirm(`${title}\n\n${text}`);
    return Promise.resolve(checkLabel ? { ok, checked: ok && !!checkChecked } : ok);
  }
  $("#modalTitle").textContent = title;
  $("#modalText").textContent = text;
  const ok = $("#modalOk");
  ok.textContent = okLabel;
  ok.className = `btn ${danger ? "danger" : "primary"}`;
  const wrap = $("#modalCheckWrap");
  const chk = $("#modalCheckInput");
  if (wrap && chk) {
    wrap.hidden = !checkLabel;
    chk.checked = !!checkChecked;
    const label = $("#modalCheckLabel");
    if (label) label.textContent = checkLabel || "";
  }
  modal.hidden = false;
  ok.focus();
  return new Promise((resolve) => {
    state.modalResolve = checkLabel
      ? (value) => resolve({ ok: !!value, checked: !!(chk && chk.checked) })
      : (value) => resolve(!!value);
  });
}

function closeModal(result) {
  const modal = $("#modal");
  if (modal) modal.hidden = true;
  const resolve = state.modalResolve;
  state.modalResolve = null;
  if (resolve) resolve(result);
}

/* ------------------------------------------------------------------ */
/* Редактор субтитров клипа                                            */
/* ------------------------------------------------------------------ */
function fmtCueTime(sec) {
  const n = Math.max(0, Number(sec) || 0);
  const m = Math.floor(n / 60);
  const s = n - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

function hideSubsError() {
  const el = $("#subsError");
  if (el) { el.hidden = true; el.textContent = ""; }
}

function showSubsError(message) {
  const el = $("#subsError");
  if (!el) { toast(message, "error", 9000); return; }
  el.textContent = message;
  el.hidden = false;
}

function readSubsRows() {
  return [...document.querySelectorAll("#subsRows .subs-row")].map((row) => ({
    start: row.querySelector(".subs-start").value.trim(),
    end: row.querySelector(".subs-end").value.trim(),
    text: row.querySelector(".subs-text").value.trim(),
  }));
}

function renderSubsModal() {
  const modal = $("#subsModal");
  const ed = state.subsEdit;
  if (!modal || !ed) return;
  const info = $("#subsInfo");
  const bits = [`Клип #${ed.candidateId}`, `длительность ${fmtTime(ed.duration)}`, `фраз: ${ed.cues.length}`];
  if (ed.title) bits.push(`заголовок: «${ed.title}»`);
  let note = "";
  if (ed.status === "published") {
    note = "\nКлип уже опубликован: правки отразятся в превью и данных проекта, но не изменят уже загруженный на YouTube файл.";
  } else if (ed.status === "exported") {
    note = "\nПосле сохранения превью и готовый файл клипа перерисуются автоматически.";
  }
  if (info) info.textContent = bits.join(" · ") + note;

  const rows = $("#subsRows");
  if (rows) {
    if (!ed.cues.length) {
      rows.innerHTML = `<div class="subs-empty-row">Фраз пока нет — нажмите «Добавить фразу».</div>`;
    } else {
      rows.innerHTML = ed.cues.map((cue, i) => `<div class="subs-row" data-idx="${i}">
        <input class="subs-start" type="number" min="0" max="${esc(ed.duration)}" step="0.05" value="${esc(cue.start)}" aria-label="Начало фразы ${i + 1}, сек">
        <input class="subs-end" type="number" min="0" max="${esc(ed.duration)}" step="0.05" value="${esc(cue.end)}" aria-label="Конец фразы ${i + 1}, сек">
        <input class="subs-text" type="text" maxlength="160" value="${esc(cue.text)}" placeholder="Текст субтитра" aria-label="Текст фразы ${i + 1}">
        <button type="button" class="copy-btn" data-subs-del="${i}" title="Удалить фразу" aria-label="Удалить фразу ${i + 1}">×</button>
      </div>`).join("");
    }
  }
  const saveBtn = $("#subsSave");
  if (saveBtn) {
    saveBtn.disabled = !!ed.saving;
    saveBtn.textContent = ed.saving ? "Сохраняю…" : (ed.status === "exported" ? "Сохранить и перерисовать" : "Сохранить субтитры");
  }
  const resetBtn = $("#subsResetAuto");
  if (resetBtn) {
    resetBtn.disabled = !!ed.saving;
    resetBtn.title = ed.resetAuto
      ? "Будет сохранён автоматический вариант субтитров"
      : "Вернуть субтитры, автоматически собранные из распознанной речи";
  }
}

function closeSubsModal(force = false) {
  if (!force && state.subsEdit && state.subsEdit.saving) return;
  const modal = $("#subsModal");
  if (modal) modal.hidden = true;
  state.subsEdit = null;
}

async function openSubsEditor(candidateId) {
  try {
    const data = await api(`/api/candidates/${candidateId}/subtitles`);
    const cand = findCandidate(candidateId);
    state.subsEdit = {
      candidateId,
      duration: Number(data.duration) || 0,
      title: data.title || "",
      cues: (data.cues || []).map((c) => ({ start: c.start, end: c.end, text: c.text || "" })),
      autoCues: (data.auto_cues || []).map((c) => ({ start: c.start, end: c.end, text: c.text || "" })),
      custom: !!data.custom,
      resetAuto: false,
      saving: false,
      status: cand ? cand.status : "",
    };
    hideSubsError();
    renderSubsModal();
    const modal = $("#subsModal");
    if (modal) modal.hidden = false;
    const first = $("#subsRows .subs-text") || $("#subsAdd");
    if (first) first.focus();
  } catch (e) {
    toast(e.message || "Не удалось открыть редактор субтитров", "error", 8000);
  }
}

function validateSubsInput() {
  const ed = state.subsEdit;
  if (!ed) return { error: "Редактор субтитров закрыт." };
  const raw = readSubsRows();
  if (raw.length > 200) return { error: "Слишком много фраз субтитров (максимум 200)." };
  if (!raw.length) return { cues: [] };
  const dur = Number(ed.duration) || 0;
  const cues = [];
  for (let i = 0; i < raw.length; i++) {
    const r = raw[i];
    const start = Number(String(r.start).replace(",", "."));
    const end = Number(String(r.end).replace(",", "."));
    if (!r.start || !r.end || !Number.isFinite(start) || !Number.isFinite(end)) {
      return { error: `Фраза ${i + 1}: укажите время начала и конца числами.` };
    }
    if (start < 0) return { error: `Фраза ${i + 1}: начало не может быть отрицательным.` };
    if (end <= start) return { error: `Фраза ${i + 1}: конец должен быть больше начала.` };
    if (dur > 0 && start >= dur) {
      return { error: `Фраза ${i + 1}: начало выходит за длительность клипа (${dur.toFixed(2)} с).` };
    }
    if (dur > 0 && end > dur + 0.001) {
      return { error: `Фраза ${i + 1}: конец выходит за длительность клипа (${dur.toFixed(2)} с).` };
    }
    const text = r.text.trim();
    if (!text) return { error: `Фраза ${i + 1}: введите текст субтитра.` };
    if (text.length > 160) return { error: `Фраза ${i + 1}: текст длиннее 160 символов.` };
    const cleanText = text.replace(/[{}]/g, "").replace(/\\/g, "").replace(/\s+/g, " ").trim();
    if (!cleanText) return { error: `Фраза ${i + 1}: текст состоит только из служебных символов.` };
    cues.push({ start, end, text: cleanText, row: i + 1 });
  }
  cues.sort((a, b) => a.start - b.start || a.end - b.end);
  for (let i = 1; i < cues.length; i++) {
    if (cues[i].start < cues[i - 1].end - 0.001) {
      return { error: `Фразы ${cues[i - 1].row} и ${cues[i].row} пересекаются по времени.` };
    }
  }
  return { cues: cues.map(({ start, end, text }) => ({ start, end, text })) };
}

function addSubsCue() {
  const ed = state.subsEdit;
  if (!ed || ed.saving) return;
  const raw = readSubsRows();
  const dur = Number(ed.duration) || 0;
  let lastEnd = 0;
  for (const row of raw) {
    const val = Number(String(row.end).replace(",", "."));
    if (Number.isFinite(val) && val > lastEnd) lastEnd = val;
  }
  let start = lastEnd;
  if (dur > 0 && start >= dur - 0.05) start = Math.max(0, dur - 1.0);
  let end = start + 1.0;
  if (dur > 0) end = Math.min(dur, end);
  if (end <= start) end = start + (dur > 0 ? Math.min(0.5, dur - start) : 0.5);
  if (end <= start) end = start + 0.05;
  ed.cues = raw.map((r) => ({ start: r.start, end: r.end, text: r.text }));
  ed.cues.push({ start: Number(start.toFixed(2)), end: Number(end.toFixed(2)), text: "" });
  ed.resetAuto = false;
  hideSubsError();
  renderSubsModal();
  const texts = [...document.querySelectorAll("#subsRows .subs-text")];
  if (texts.length) texts[texts.length - 1].focus();
}

function deleteSubsCue(index) {
  const ed = state.subsEdit;
  if (!ed || ed.saving) return;
  const raw = readSubsRows();
  raw.splice(index, 1);
  ed.cues = raw;
  ed.resetAuto = false;
  hideSubsError();
  renderSubsModal();
}

function resetSubsAuto() {
  const ed = state.subsEdit;
  if (!ed || ed.saving) return;
  ed.cues = ed.autoCues.map((c) => ({ start: c.start, end: c.end, text: c.text }));
  ed.resetAuto = true;
  hideSubsError();
  renderSubsModal();
}

async function saveSubsEditor() {
  const ed = state.subsEdit;
  if (!ed || ed.saving) return;
  let payload;
  if (ed.resetAuto) {
    payload = { reset: true };
  } else {
    const checked = validateSubsInput();
    if (checked.error) { showSubsError(checked.error); return; }
    payload = { cues: checked.cues };
  }
  hideSubsError();
  ed.saving = true;
  renderSubsModal();
  const rowNode = $("#subsRows");
  if (rowNode) rowNode.querySelectorAll("input,button").forEach((el) => { el.disabled = true; });
  const cancelBtn = $("#subsCancel");
  if (cancelBtn) cancelBtn.disabled = true;
  const addBtn = $("#subsAdd");
  if (addBtn) addBtn.disabled = true;
  try {
    const res = await api(`/api/candidates/${ed.candidateId}/subtitles`, { method: "PUT", body: payload });
    closeSubsModal(true);
    const msg = res.export_job_id
      ? "Субтитры сохранены. Превью и готовый клип перерисовываются…"
      : (res.preview_job_id ? "Субтитры сохранены. Превью обновляется…" : "Субтитры сохранены");
    toast(msg, "ok", 6000);
    await load(false);
  } catch (e) {
    ed.saving = false;
    renderSubsModal();
    if (rowNode) rowNode.querySelectorAll("input,button").forEach((el) => { el.disabled = false; });
    if (cancelBtn) cancelBtn.disabled = false;
    if (addBtn) addBtn.disabled = false;
    showSubsError(e.message || "Не удалось сохранить субтитры");
  }
}

function findCandidate(id) {
  return (state.data?.candidates || []).find((c) => c.id === id) || null;
}

/* ------------------------------------------------------------------ */
/* Зависимости: ffmpeg + Whisper (проверка и установка из диалога)      */
/* ------------------------------------------------------------------ */
function missingDeps(info = state.deps) {
  return ((info && info.components) || []).filter((c) => !c.ok);
}

function depsShortNames(info = state.deps) {
  return missingDeps(info).map((c) => (c.id === "ffmpeg" ? "ffmpeg" : "Whisper"));
}

function depsJobActive() {
  return (state.data?.active_jobs || []).some((j) => j.kind === "deps");
}

function syncDepsInstallBtn() {
  const modal = $("#depsModal");
  const btn = $("#depsInstall");
  if (!modal || !btn) return;
  const checked = [...modal.querySelectorAll(".deps-check:not(:disabled)")].filter((x) => x.checked);
  btn.disabled = checked.length === 0 || depsJobActive();
  btn.textContent = checked.length ? `Скачать выбранное (${checked.length})` : "Скачать выбранное";
}

function openDepsModal() {
  const modal = $("#depsModal");
  if (!modal || !state.deps) return;
  const missing = missingDeps();
  const okComps = (state.deps.components || []).filter((c) => c.ok);
  const text = $("#depsText");
  if (text) {
    text.textContent = missing.length
      ? "Для анализа видео нужны ffmpeg и Whisper. Отметьте недостающее — программа скачает и установит его в фоне в папку данных, после чего можно начинать."
      : "Все необходимые компоненты на месте.";
  }
  const list = $("#depsList");
  if (list) {
    const rows = [];
    for (const c of missing) {
      const installable = c.installable !== false;
      const size = c.size_text ? `<span class="deps-size">${esc(c.size_text)}</span>` : "";
      let manual = "";
      if (!installable) {
        manual = `<span class="deps-manual">${c.manual
          ? `Установите вручную: <code>${esc(c.manual)}</code>`
          : "Автоматическая установка для этого компонента недоступна — установите вручную."}</span>`;
      }
      rows.push(`<label class="deps-item ${installable ? "" : "disabled"}">
        <input type="checkbox" class="deps-check" value="${esc(c.id)}" ${installable ? "checked" : "disabled"}>
        <span class="deps-body">
          <span class="deps-title">${esc(c.title)}${size}</span>
          <span class="deps-detail">${esc(c.detail || "")}</span>
          ${manual}
        </span>
      </label>`);
    }
    if (okComps.length) {
      rows.push(`<div class="deps-ok-line">Уже готово: ${esc(okComps.map((c) => c.title).join(", "))}</div>`);
    }
    list.innerHTML = rows.join("");
  }
  const note = $("#depsNote");
  if (note) {
    const err = state.depsLastError;
    note.hidden = !err;
    note.textContent = err ? `Предыдущая попытка установки не удалась: ${err}` : "";
  }
  modal.hidden = false;
  syncDepsInstallBtn();
  const first = modal.querySelector(".deps-check:not(:disabled)") || $("#depsInstall");
  if (first) first.focus();
}

function closeDepsModal() {
  const modal = $("#depsModal");
  if (modal) modal.hidden = true;
}

/* Проверяет окружение; при нехватке компонентов открывает диалог с предложением скачать. */
async function checkDeps({ openIfMissing = true, explicit = false, note = null } = {}) {
  try {
    const info = await api("/api/deps");
    state.deps = info;
    state.depsLastError = note || null;
    if (info.ok) {
      closeDepsModal();
      if (explicit) toast("Проверка пройдена: ffmpeg и Whisper на месте", "ok", 4000);
    } else if (depsJobActive()) {
      closeDepsModal(); // установка уже идёт — прогресс виден в плашке
    } else if (openIfMissing) {
      openDepsModal();
    }
    renderHeader();
    renderSettingsHint();
    return info;
  } catch (e) {
    if (explicit) toast(e.message || "Не удалось проверить зависимости", "error", 7000);
    return null;
  }
}

/* Обработка завершения фоновой установки зависимостей (вызывается из fullRender). */
function flushDepsCheck() {
  if (!state.depsPendingCheck) return;
  state.depsPendingCheck = false;
  const note = state.depsPendingError;
  state.depsPendingError = null;
  checkDeps({ openIfMissing: true, note });
}

async function startDepsInstall() {
  const modal = $("#depsModal");
  if (!modal) return;
  const ids = [...modal.querySelectorAll(".deps-check:not(:disabled)")]
    .filter((x) => x.checked).map((x) => x.value);
  if (!ids.length) { toast("Отметьте, что скачать", "error"); return; }
  const btn = $("#depsInstall");
  if (btn) btn.disabled = true;
  try {
    await api("/api/deps/install", { method: "POST", body: { components: ids } });
    const names = ids.map((id) => DEPS_LABELS[id] || id).join(", ");
    closeDepsModal();
    toast(`Загрузка запущена: ${names}`, "ok", 5000);
    await load(false);
  } catch (e) {
    if (btn) btn.disabled = false;
    toast(e.message || "Не удалось запустить установку", "error", 8000);
  }
}

/* Не пускает в загрузку/анализ, пока не установлены обязательные компоненты. */
function ensureDepsReady() {
  const missing = missingDeps();
  if (!missing.length) return true;
  if (depsJobActive()) {
    toast("Зависимости ещё устанавливаются — дождитесь окончания загрузки", "", 5000);
    return false;
  }
  openDepsModal();
  toast(`Сначала установите недостающее: ${depsShortNames().join(", ")}`, "error", 6500);
  return false;
}

async function copyText(text, okMessage) {
  if (!text) { toast("Нечего копировать", "error"); return; }
  try {
    await navigator.clipboard.writeText(text);
    toast(okMessage, "ok");
  } catch (_) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); toast(okMessage, "ok"); }
    catch (e) { toast("Не удалось скопировать в буфер обмена", "error"); }
    ta.remove();
  }
}

/* ------------------------------------------------------------------ */
/* Загрузка данных и опрос                                             */
/* ------------------------------------------------------------------ */
function jobDoneMessage(job) {
  const r = job.result || {};
  if (job.kind === "analyze") {
    const mode = r.clip_mode === "full"
      ? " · всё видео"
      : r.clip_mode === "count" ? ` · задано ${r.clip_limit ?? "—"}` : "";
    return `Анализ завершён: кандидатов ${r.candidates ?? "—"}${mode}, превью ${r.previews ?? 0}`;
  }
  if (job.kind === "train") {
    const rho = r.cv_spearman != null ? `, CV Spearman ${r.cv_spearman}` : "";
    return `Ранкер обучен на ${r.n_samples ?? "?"} клипах${rho}`;
  }
  if (job.kind === "export") return "Клип экспортирован в папку экспорта";
  if (job.kind === "download") {
    return r.title ? `Видео «${r.title}» скачано, анализ запущен` : "Видео скачано, анализ запущен";
  }
  if (job.kind === "preview") return "Превью готово";
  if (job.kind === "deps") {
    const names = (r.installed || []).map((id) => DEPS_LABELS[id] || id);
    return names.length ? `Установлено: ${names.join(", ")}` : "Зависимости установлены";
  }
  return `Готово: ${job.kind_label || job.kind}`;
}

function handleJobs(data) {
  let finished = false;
  if (!state.initialized) {
    for (const j of data.jobs) state.seenJobs.add(j.id);
    state.initialized = true;
    return false;
  }
  const ordered = [...data.jobs].reverse();
  for (const j of ordered) {
    if (state.seenJobs.has(j.id)) continue;
    if (j.status === "done" || j.status === "error") {
      state.seenJobs.add(j.id);
      finished = true;
      if (j.kind === "deps") {
        state.depsPendingCheck = true;
        state.depsPendingError = j.status === "error" ? (j.error || "ошибка") : null;
      }
      if (j.status === "error") toast(`Задача «${j.kind_label || j.kind}»: ${j.error || "ошибка"}`, "error", 9000);
      else toast(jobDoneMessage(j), "ok", 5500);
    }
  }
  return finished;
}

async function load(showErrors = true) {
  try {
    const data = await api("/api/overview");
    state.data = data;
    state.activeWas = data.active_jobs.length;
    handleJobs(data);
    fullRender();
  } catch (e) {
    if (showErrors) toast(e.message || "Не удалось получить данные", "error", 7000);
  }
}

async function poll() {
  if (!state.initialized || state.uploadBusy || !state.data) return;
  if (document.hidden) return;
  try {
    const data = await api("/api/overview");
    const wasActive = state.activeWas;
    state.data = data;
    state.activeWas = data.active_jobs.length;
    const finished = handleJobs(data);
    if (data.active_jobs.length > 0) {
      renderHeader();
      renderJobBanner();
      renderSources();
      renderStats();
    } else if (wasActive > 0 || finished) {
      fullRender();
    }
  } catch (_) { /* тихо игнорируем сетевые сбои опроса */ }
}

function fullRender() {
  if (!state.data) return;
  renderHeader();
  renderJobBanner();
  renderStats();
  renderSources();
  renderRanker();
  renderMainTabs();
  renderTabs();
  renderCandidates();
  const cfg = state.data.config;
  const dd = $("#dataDir"); if (dd) dd.textContent = cfg.data_dir;
  const ed = $("#exportDir"); if (ed) ed.textContent = cfg.export_dir;
  const av = $("#appVersion"); if (av) av.textContent = `${cfg.app_name || "Shorts Cutter"} v${cfg.app_version || "?"} (build ${cfg.app_build || "?"})`;
  syncClipControls();
  renderSettings();
  flushDepsCheck();
}

function pluralRu(n, one, few, many) {
  const a = Math.abs(Number(n)) % 100, b = a % 10;
  if (a > 10 && a < 20) return many;
  if (b === 1) return one;
  if (b >= 2 && b <= 4) return few;
  return many;
}

/* Режим нарезки: авто (лучшие клипы), count (N клипов), full (всё видео без пропусков). */
function clipModeText(src) {
  if (src && src.clip_mode === "full") return "нарезка: всё видео";
  if (src && src.clip_mode === "count") {
    const n = src.clip_limit ?? "?";
    return `нарезка: ${n} ${pluralRu(n, "клип", "клипа", "клипов")}`;
  }
  return "нарезка: авто";
}

function syncClipControls() {
  const modeSel = $("#clipMode");
  const wrap = $("#clipCountWrap");
  const cnt = $("#clipCount");
  const hint = $("#clipModeHint");
  if (!modeSel) return;
  const mode = modeSel.value || "auto";
  const cfg = state.data?.config || {};
  const max = Math.max(1, Number(cfg.clip_limit_max) || 100);
  const maxAuto = Math.max(1, Number(cfg.max_candidates) || 12);
  const target = Number(cfg.clip_target) || 32;
  if (wrap) wrap.hidden = mode !== "count";
  if (cnt) {
    cnt.max = String(max);
    cnt.disabled = mode !== "count";
    if (mode !== "count") cnt.classList.remove("invalid");
  }
  if (hint) {
    if (mode === "full") {
      hint.textContent = `Всё видео режется на последовательные клипы без пропусков и наложений — от начала до конца, ориентир ~${target} с (в пределах ${cfg.clip_min ?? 15}–${cfg.clip_max ?? 58} с).`;
    } else if (mode === "count") {
      hint.textContent = `Будут отобраны лучшие непересекающиеся клипы — ровно столько, сколько получится, но не больше заданного числа (от 1 до ${max}).`;
    } else {
      hint.textContent = `Авто: лучшие непересекающиеся фрагменты ${cfg.clip_min ?? 15}–${cfg.clip_max ?? 58} с, не больше ${maxAuto} кандидатов.`;
    }
  }
}

/* Читает выбранный режим нарезки; при ошибке показывает тост и возвращает null. */
function readClipOptions() {
  const mode = $("#clipMode")?.value || "auto";
  if (mode === "count") {
    const inp = $("#clipCount");
    const max = Math.max(1, Number(state.data?.config?.clip_limit_max) || 100);
    const raw = String(inp?.value ?? "").trim();
    const n = Number(raw);
    if (!raw || !Number.isInteger(n) || n < 1 || n > max) {
      if (inp) { inp.classList.add("invalid"); inp.focus(); }
      toast(`Укажите целое количество клипов от 1 до ${max}`, "error", 6000);
      return null;
    }
    if (inp) inp.classList.remove("invalid");
    return { clip_mode: "count", clip_limit: n };
  }
  return { clip_mode: mode === "full" ? "full" : "auto", clip_limit: null };
}

function renderMainTabs() {
  const nav = $("#mainTabs");
  if (!nav || !state.data) return;
  const c = state.data.counts;
  const counts = { review: c.candidates, sources: c.sources, train: null, settings: null, help: null };
  nav.querySelectorAll("[data-section]").forEach((btn) => {
    const key = btn.dataset.section;
    const active = key === state.section;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
    const cnt = btn.querySelector(".cnt");
    if (cnt) cnt.textContent = counts[key] == null ? "" : String(counts[key]);
  });
  document.querySelectorAll("[data-section-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.sectionPanel !== state.section;
  });
}

function setSection(section) {
  if (!["review", "sources", "train", "settings", "help"].includes(section)) section = "review";
  state.section = section;
  if (state.data) renderMainTabs();
  if (section === "settings") { loadSettings(false); loadYtdlpStatus(false); }
}

/* ------------------------------------------------------------------ */
/* Настройки: Whisper, устройство, папка экспорта, производительность  */
/* ------------------------------------------------------------------ */
function fillSettingsSelect(sel, options, value) {
  if (!sel) return;
  const list = Array.isArray(options) ? options : [];
  sel.innerHTML = list.map((o) => {
    const suffix = o.size ? ` (${o.size})` : "";
    return `<option value="${esc(o.value)}">${esc(o.label || o.value)}${esc(suffix)}</option>`;
  }).join("");
  const val = value == null ? "" : String(value);
  if (val && ![...sel.options].some((o) => o.value === val)) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = val;
    sel.appendChild(opt);
  }
  sel.value = val;
}

function renderSettings(force = false) {
  const form = $("#settingsForm");
  const s = state.settings;
  if (!form || !s) return;
  const values = s.values || s;
  if (force || !state.settingsDirty) {
    const opts = s.options || {};
    fillSettingsSelect($("#setWhisperModel"), opts.whisper_models, values.whisper_model);
    fillSettingsSelect($("#setWhisperDevice"), opts.whisper_devices, values.whisper_device);
    fillSettingsSelect($("#setPerformanceMode"), opts.performance_modes, values.performance_mode);
    const exp = $("#setExportDir");
    if (exp) exp.value = values.export_dir || "";
  }
  renderSettingsHint();
}

function renderYtdlpStatus(st) {
  const el = $("#ytdlpStatus");
  if (!el || !st) return;
  const cur = st.current || "?";
  const bundled = st.bundled && st.bundled !== cur ? ` (встроенная ${st.bundled})` : "";
  const loaded = st.loaded ? ` · загружена ${st.loaded}${st.source === "updated" ? " (обновлённая)" : ""}` : "";
  const latest = st.latest ? ` · на PyPI: ${st.latest}` : "";
  const upd = st.update_available ? " · доступно обновление" : "";
  el.textContent = `${cur}${bundled}${loaded}${latest}${upd}`;
  const hint = $("#ytdlpHint");
  if (hint && st.error) hint.textContent = `Проверка: ${st.error}`;
}

async function loadYtdlpStatus(remote = false) {
  try {
    renderYtdlpStatus(await api(`/api/ytdlp${remote ? "?remote=1" : ""}`));
  } catch (e) {
    const el = $("#ytdlpStatus");
    if (el) el.textContent = "статус недоступен";
  }
}

async function updateYtdlp() {
  if (state.ytdlpBusy) return;
  state.ytdlpBusy = true;
  const hint = $("#ytdlpHint");
  if (hint) hint.textContent = "запускаю обновление…";
  try {
    await api("/api/ytdlp/update", { method: "POST", body: {} });
    if (hint) hint.textContent = "обновление идёт в фоне — прогресс в плашке под шапкой";
    toast("Обновление yt-dlp запущено", "ok", 4000);
  } catch (e) {
    if (hint) hint.textContent = e.message || "не удалось запустить";
    toast(e.message || "Не удалось запустить обновление yt-dlp", "error", 7000);
  } finally {
    state.ytdlpBusy = false;
  }
}

function renderSettingsHint() {
  const el = $("#settingsHint");
  const s = state.settings;
  if (!el || !s) return;
  const values = s.values || s;
  const dep = state.deps && state.deps.whisper;
  let modelLine;
  if (dep) {
    modelLine = dep.ok
      ? `Модель «${values.whisper_model}» готова к работе.`
      : `Модель «${values.whisper_model}» не готова${dep.error ? `: ${dep.error}` : ""}. После сохранения откроется окно загрузки.`;
  } else {
    modelLine = `Модель «${values.whisper_model}»: проверяю наличие…`;
  }
  const cpu = Number(s.cpu_count) || 1;
  const bg = Number(s.threads_background) || Math.max(1, Math.floor(cpu / 2));
  const mx = Number(s.threads_maximum) || cpu;
  el.innerHTML = `<div>${esc(modelLine)}</div>
    <div>Ядер CPU: <b>${esc(cpu)}</b> · фоновый режим — до <b>${esc(bg)}</b> потоков, максимальный — <b>${esc(mx)}</b>.</div>
    <div>Действует сейчас: модель <b>${esc(values.whisper_model)}</b>, устройство <b>${esc(DEVICE_LABELS[values.whisper_device] || values.whisper_device)}</b>, режим <b>${esc(PERFORMANCE_LABELS[values.performance_mode] || values.performance_mode)}</b>, экспорт в <code>${esc(values.export_dir)}</code>.</div>`;
}

async function loadSettings(showErrors = false) {
  try {
    state.settings = await api("/api/settings");
    renderSettings(false);
  } catch (e) {
    if (showErrors) toast(e.message || "Не удалось загрузить настройки", "error", 7000);
  }
}

function readSettingsForm() {
  return {
    whisper_model: ($("#setWhisperModel")?.value || "").trim(),
    whisper_device: ($("#setWhisperDevice")?.value || "").trim(),
    export_dir: ($("#setExportDir")?.value || "").trim(),
    performance_mode: ($("#setPerformanceMode")?.value || "").trim(),
  };
}

async function saveSettings(ev) {
  if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
  if (state.settingsSaving) return;
  const hint = $("#settingsSaveHint");
  const btn = $("#saveSettingsBtn");
  const payload = readSettingsForm();
  state.settingsSaving = true;
  if (btn) { btn.disabled = true; btn.textContent = "Сохраняю…"; }
  if (hint) hint.textContent = "";
  try {
    const res = await api("/api/settings", { method: "PUT", body: payload });
    state.settings = res;
    state.settingsDirty = false;
    renderSettings(true);
    if (hint) hint.textContent = `Сохранено в ${new Date().toLocaleTimeString("ru-RU")}`;
    toast("Настройки сохранены", "ok", 4500);
    await load(false);
    await checkDeps({ openIfMissing: true });
    // уточняем статус модели после проверки зависимостей, не сбрасывая форму
    try { state.settings = await api("/api/settings"); renderSettings(false); } catch (_) { /* не критично */ }
  } catch (e) {
    if (hint) hint.textContent = "Не сохранено";
    toast(e.message || "Не удалось сохранить настройки", "error", 9000);
  } finally {
    state.settingsSaving = false;
    if (btn) { btn.disabled = false; btn.textContent = "Сохранить настройки"; }
  }
}

async function resetSettings() {
  const s = state.settings;
  if (!s) return;
  const d = s.defaults || {};
  const values = {
    whisper_model: d.whisper_model ?? "",
    whisper_device: d.whisper_device ?? "auto",
    export_dir: d.export_dir ?? "",
    performance_mode: d.performance_mode ?? "background",
  };
  const opts = s.options || {};
  fillSettingsSelect($("#setWhisperModel"), opts.whisper_models, values.whisper_model);
  fillSettingsSelect($("#setWhisperDevice"), opts.whisper_devices, values.whisper_device);
  fillSettingsSelect($("#setPerformanceMode"), opts.performance_modes, values.performance_mode);
  const exp = $("#setExportDir");
  if (exp) exp.value = values.export_dir;
  state.settingsDirty = true;
  await saveSettings();
}

/* ------------------------------------------------------------------ */
/* Рендеры верхнего уровня                                             */
/* ------------------------------------------------------------------ */
function renderHeader() {
  const el = $("#headerChips");
  if (!el || !state.data) return;
  const cfg = state.data.config;
  const r = state.data.ranker;
  const chips = [];
  if (depsJobActive()) {
    chips.push(`<span class="chip"><span class="dot"></span>Зависимости: <b>установка…</b></span>`);
  } else if (state.deps) {
    if (state.deps.ok) {
      chips.push(`<button type="button" class="chip chip-btn on" data-action="check-deps" title="Проверить наличие ffmpeg и Whisper"><span class="dot"></span>ffmpeg + Whisper <b>готовы</b></button>`);
    } else {
      chips.push(`<button type="button" class="chip chip-btn warn" data-action="check-deps" title="Проверить и скачать недостающие компоненты"><span class="dot"></span>Не хватает: <b>${esc(depsShortNames().join(", "))}</b></button>`);
    }
  }
  const whisperOk = state.deps ? !!state.deps.whisper?.ok : null;
  const devLabel = DEVICE_LABELS[cfg.whisper_device] || cfg.whisper_device || "авто";
  chips.push(whisperOk === false
    ? `<span class="chip warn" title="Модель Whisper, устройство и язык распознавания"><span class="dot"></span>Whisper <b>${esc(cfg.whisper_model)}</b> · ${esc(devLabel)} · не готов</span>`
    : `<span class="chip" title="Модель Whisper, устройство и язык распознавания"><span class="dot"></span>Whisper <b>${esc(cfg.whisper_model)}</b> · ${esc(devLabel)} · ${esc(cfg.whisper_language)}</span>`);
  const perfLabel = PERFORMANCE_LABELS[cfg.performance_mode] || cfg.performance_mode || "фоновый";
  const perfThreads = cfg.performance_mode === "maximum" ? cfg.threads_maximum : cfg.threads_background;
  chips.push(`<span class="chip" title="Режим производительности: фоновый бережёт ресурсы ПК, максимальный использует все ядра"><span class="dot"></span>Режим <b>${esc(perfLabel)}</b>${perfThreads ? ` · ${esc(perfThreads)} потоков` : ""}</span>`);
  chips.push(cfg.llm_enabled
    ? `<span class="chip on"><span class="dot"></span>LLM-скоринг <b>вкл</b></span>`
    : `<span class="chip"><span class="dot"></span>LLM-скоринг <b>выкл</b> (эвристика)</span>`);
  chips.push(r.active
    ? `<span class="chip on"><span class="dot"></span>Ранкер <b>обучен</b> (${r.n_samples})</span>`
    : `<span class="chip warn"><span class="dot"></span>Ранкер <b>не обучен</b> (${r.n_labeled}/${r.min_required})</span>`);
  chips.push(`<span class="chip">Экспорт <b>${esc(cfg.target)}</b></span>`);
  chips.push(`<span class="chip">Загрузка на YouTube <b>вручную</b></span>`);
  el.innerHTML = chips.join("");
}

function renderJobBanner() {
  const el = $("#jobBanner");
  if (!el) return;
  const active = state.data?.active_jobs || [];
  if (!active.length) { el.innerHTML = ""; return; }
  const parts = active.map((j) => {
    const m = /^(\d+)%/.exec(j.progress || "");
    const pct = m ? Math.max(3, Math.min(100, Number(m[1]))) : 6;
    const title = `${j.kind_label || j.kind}${j.ref_id ? " #" + j.ref_id : ""}`;
    return `<div class="job-banner-inner">
      <div class="job-line">
        <span class="spinner"></span>
        <span class="job-title">${esc(title)}</span>
        <span class="job-progress">${esc(j.progress || "в очереди")}</span>
        <span class="job-state">${j.status === "running" ? "выполняется" : "в очереди"}</span>
      </div>
      <div class="job-bar"><i style="width:${pct}%"></i></div>
    </div>`;
  });
  el.innerHTML = parts.join("");
}

function renderStats() {
  const el = $("#statsRow");
  if (!el || !state.data) return;
  const c = state.data.counts;
  const tiles = [
    { label: "Кандидаты", value: c.candidates, sub: "фрагментов найдено", cls: "" },
    { label: "Ждут ревью", value: c.candidate, sub: "новые, без решения", cls: "accent" },
    { label: "Одобрено", value: c.approved, sub: "готовы к экспорту", cls: "green" },
    { label: "Экспортировано", value: c.exported, sub: "файлы в папке экспорта", cls: "" },
    { label: "Опубликовано", value: c.published, sub: "загружены вручную", cls: "yellow" },
  ];
  el.innerHTML = tiles.map((t) => `<div class="stat-card ${t.cls}">
      <div class="label">${t.label}</div>
      <div class="value">${t.value}</div>
      <div class="sub">${t.sub}</div>
    </div>`).join("");
}

function renderSources() {
  const el = $("#sourcesList");
  const hint = $("#sourcesHint");
  if (!el || !state.data) return;
  const sources = state.data.sources || [];
  const allCands = state.data.candidates || [];
  const activeJobs = state.data.active_jobs || [];
  if (hint) hint.textContent = sources.length ? `${sources.length} шт.` : "";
  if (!sources.length) {
    el.innerHTML = `<div class="empty-hint">Пока нет источников. Загрузите видео или укажите путь к файлу выше — анализ запустится автоматически.</div>`;
    return;
  }
  el.innerHTML = sources.map((s) => {
    const st = SOURCE_STATUS_LABELS[s.status] || s.status;
    const meta = [];
    if (s.duration) meta.push(fmtTime(s.duration));
    if (s.width && s.height) meta.push(`${s.width}×${s.height}`);
    meta.push(`кандидатов: ${s.candidates_count}`);
    meta.push(clipModeText(s));
    if (s.backend) meta.push(esc(s.backend));
    let extra = "";
    if (s.status === "processing" && s.progress) extra = `<div class="source-meta">${esc(s.progress)}</div>`;
    if (s.status === "error" && s.error) extra = `<div class="source-err">${esc(s.error)}</div>`;
    const busy = activeJobs.some(
      (j) => (j.kind === "analyze" && j.ref_id === s.id) ||
        (["preview", "export"].includes(j.kind) && allCands.some((c) => c.source_id === s.id && c.id === j.ref_id))
    );
    const hasPublished = Number(s.published_count || 0) > 0;
    const retry = s.status === "error"
      ? `<button type="button" class="btn small ghost" data-action="reanalyze" data-id="${s.id}">Повторить</button>`
      : "";
    const canSave = s.status === "ready" && !busy && !state.savingId;
    const saving = state.savingId === s.id;
    const save = `<button type="button" class="btn small cyan" data-action="save-project" data-id="${s.id}" ${canSave ? "" : "disabled"} title="Сохранить ZIP: данные источника, кандидаты со статусами, экспортированные клипы и (по желанию) исходное видео">${saving ? "Сохраняю…" : "Сохранить проект"}</button>`;
    const canDelete = s.status !== "processing" && !busy && !hasPublished;
    const delTitle = hasPublished
      ? "Нельзя удалить: есть опубликованные клипы, их статистика нужна для обучения ранкера"
      : "Удалить проект: источник, его клипы и созданные файлы (сохранённые архивы остаются)";
    const del = `<button type="button" class="btn small danger" data-action="delete-source" data-id="${s.id}" ${canDelete ? "" : "disabled"} title="${delTitle}">Удалить проект</button>`;
    let archive = "";
    const a = s.last_archive;
    if (a) {
      const when = String(a.created_at || "").slice(0, 10);
      const link = a.exists
        ? ` <a class="browser-only" href="${esc(a.download_url)}" download="${esc(a.filename)}" title="Скачать сохранённый ZIP">скачать</a>`
        : ' <span>· файл не найден</span>';
      archive = `<div class="archive-line" title="${esc(a.path)}">Архив: <code>${esc(a.filename)}</code> · ${fmtBytes(a.size_bytes)} · ${esc(when)}${link}</div>`;
    }
    return `<div class="source-item">
      <span class="source-dot ${esc(s.status)}"></span>
      <div class="source-main">
        <div class="source-name">#${s.id} · ${esc(s.filename)}</div>
        <div class="source-meta">${meta.join(" · ")}</div>
        ${extra}
        ${archive}
      </div>
      <div class="source-actions">
        ${retry}
        ${save}
        ${del}
        <span class="source-badge ${esc(s.status)}">${esc(st)}</span>
      </div>
    </div>`;
  }).join("");
}

function renderRanker() {
  const el = $("#rankerPanel");
  if (!el || !state.data) return;
  const r = state.data.ranker;
  const pct = Math.min(100, Math.round(100 * r.n_labeled / Math.max(1, r.min_required)));
  const training = (state.data.active_jobs || []).some((j) => j.kind === "train");
  const disabled = r.n_labeled < r.min_required || training;
  const btnLabel = training ? "Обучение идёт…" : (r.active ? "Переобучить ранкер" : "Обучить ранкер");
  let text;
  if (r.active) {
    text = `Модель активна: обучена на <b>${r.n_samples}</b> клипах${r.trained_at ? ` (${esc(String(r.trained_at).slice(0, 10))})` : ""}. ` +
      `Итоговый балл = ${Math.round((1 - r.blend) * 100)}% эвристика + ${Math.round(r.blend * 100)}% ML-прогноз; неопубликованные клипы пересчитаны.`;
  } else {
    text = `Пока работает только эвристика${state.data.config.llm_enabled ? " + LLM" : ""}. ` +
      `Внесите статистику по опубликованным клипам — после <b>${r.min_required}</b> можно обучить ранкер, и он начнёт подмешиваться к оценке.`;
  }
  const meta = [];
  meta.push(`<span class="badge-soft">Данных: <b>${r.n_labeled}</b> / ${r.min_required}</span>`);
  if (r.active) {
    meta.push(`<span class="badge-soft">CV Spearman: <b>${r.cv_spearman != null ? r.cv_spearman : "мало данных"}</b></span>`);
    meta.push(`<span class="badge-soft">Признаков: <b>${r.n_features ?? "—"}</b></span>`);
  }
  el.innerHTML = `
    <div class="ranker-text">${text}</div>
    <div class="ranker-progress"><i style="width:${pct}%"></i></div>
    <div class="ranker-row">
      <div class="ranker-meta">${meta.join("")}</div>
      <button class="btn ${r.active ? "ghost" : "success"} small" data-action="train" ${disabled ? "disabled" : ""}>${btnLabel}</button>
    </div>
    <div class="hint" style="margin-top:8px">Цель обучения: log(просмотры) × удержание × вовлечённость (лайки/комменты/шеры). Вносите снимок статистики в одном чекпоинте — например, через 72 часа после публикации.</div>
  `;
}

function renderTabs() {
  const el = $("#tabs");
  if (!el || !state.data) return;
  const c = state.data.counts;
  const tabs = [
    ["all", "Все", c.candidates],
    ["candidate", "Новые", c.candidate],
    ["approved", "Одобренные", c.approved],
    ["exported", "Экспортированные", c.exported],
    ["published", "Опубликованные", c.published],
    ["rejected", "Отклонённые", c.rejected],
  ];
  el.innerHTML = tabs.map(([key, label, count]) =>
    `<button type="button" class="tab ${state.filter === key ? "active" : ""}" data-filter="${key}">${label}<span class="cnt">${count}</span></button>`
  ).join("");
}

/* ------------------------------------------------------------------ */
/* Карточки кандидатов                                                 */
/* ------------------------------------------------------------------ */
function verdict(score) {
  if (score == null) return { label: "Без оценки", cls: "low" };
  if (score >= 70) return { label: "Высокий потенциал", cls: "high" };
  if (score >= 55) return { label: "Хороший потенциал", cls: "mid" };
  if (score >= 42) return { label: "Средний потенциал", cls: "mid" };
  return { label: "Слабый потенциал", cls: "low" };
}

function isCandidateBusy(c) {
  return (state.data.active_jobs || []).some((j) => (j.kind === "export" || j.kind === "preview") && j.ref_id === c.id);
}

function factorBar(value) {
  const v = Math.max(0, Math.min(100, Number(value) || 0));
  const cls = v >= 65 ? "high" : v >= 45 ? "mid" : "low";
  return `<i class="${cls}" style="width:${v}%"></i>`;
}

function statInput(name, label, value, step = "1", min = "0", max = null) {
  const val = value == null ? "" : esc(value);
  return `<div class="form-row">
    <label class="field-label">${esc(label)}</label>
    <input type="number" name="${esc(name)}" step="${esc(step)}" min="${esc(min)}" ${max != null ? `max="${esc(max)}"` : ""} value="${val}" placeholder="—">
  </div>`;
}

function nextStepHTML(c, busy) {
  const modeLabel = RENDER_MODE_LABELS[c.render_mode] || c.render_mode || "—";
  const reexport = busy
    ? `<button type="button" class="btn ghost small" disabled>Экспорт идёт…</button>`
    : `<button type="button" class="btn ghost small" data-action="export" data-id="${c.id}">Экспортировать заново</button>`;
  return `<form class="publish-form forms" data-id="${c.id}">
    <div class="next-title">Файл готов к ручной загрузке на YouTube <span class="hint">· режим рендера: ${esc(modeLabel)}</span></div>
    <div class="path-box">
      <code>${esc(c.export_abs || "—")}</code>
      <button type="button" class="copy-btn desktop-only" data-action="open-folder" data-id="${c.id}">Открыть папку</button>
      <button type="button" class="copy-btn" data-action="copy-path" data-id="${c.id}">Копировать путь</button>
    </div>
    <div class="hint">Загрузите <b>short.mp4</b> вручную на YouTube (заголовок и описание скопируйте кнопками в карточке). Затем отметьте публикацию:</div>
    <div class="form-row inline">
      <div class="form-row">
        <label class="field-label">Дата публикации</label>
        <input type="date" name="published_at" value="${todayISO()}">
      </div>
      <div class="form-row">
        <label class="field-label">Ссылка на Shorts (необязательно)</label>
        <input type="url" name="url" placeholder="https://youtube.com/shorts/…">
      </div>
    </div>
    <div class="form-actions">
      <button type="submit" class="btn success">Отметить опубликованным</button>
      ${reexport}
      <span class="hint">После отметки появится форма статистики.</span>
    </div>
  </form>`;
}

function publishedHTML(c) {
  const pub = c.publication || {};
  const outcome = c.outcome;
  let outPill = "";
  if (outcome && outcome.percentile != null) {
    const cls = outcome.percentile >= 60 ? "" : "low";
    outPill = `<span class="pill outcome ${cls}">Факт: ${Math.round(outcome.percentile)}-й перцентиль${outcome.n ? " · n=" + outcome.n : ""}</span>`;
  } else {
    outPill = `<span class="pill">Статистика ещё не внесена</span>`;
  }
  const links = [];
  if (pub.url) links.push(`<a href="${esc(pub.url)}" target="_blank" rel="noopener" data-external-url="${esc(pub.url)}">Shorts ↗</a>`);
  if (c.export_web) links.push(`<a href="${esc(c.export_web)}" target="_blank" rel="noopener" data-export-file="${c.id}">файл ↗</a>`);
  if (c.export_web) links.push(`<button type="button" class="link-btn desktop-only" data-action="open-folder" data-id="${c.id}">папка</button>`);
  return `<div class="pub-box">
    <div class="pub-head">
      <span><b>Опубликован:</b> ${esc(pub.published_at || "—")}</span>
      ${links.join(" ")}
      ${outPill}
    </div>
    <form class="stats-form forms" data-id="${c.id}">
      <div class="stats-grid">
        ${statInput("views", "Просмотры", pub.views)}
        ${statInput("avg_view_pct", "Удержание, %", pub.avg_view_pct, "0.1", "0", "200")}
        ${statInput("likes", "Лайки", pub.likes)}
        ${statInput("comments", "Комментарии", pub.comments)}
        ${statInput("shares", "Шеры", pub.shares)}
        ${statInput("subs_gained", "+ Подписчики", pub.subs_gained)}
      </div>
      <div class="form-actions">
        <button type="submit" class="btn primary">Сохранить статистику</button>
        <span class="hint">Снимок на 72-й час после публикации. Ранкер учится на композите: log(просмотры) × удержание × вовлечённость.</span>
      </div>
    </form>
  </div>`;
}

function cardHTML(c) {
  const busy = isCandidateBusy(c);
  const v = verdict(c.score);
  const scoreNum = c.score != null ? Math.round(c.score) : "—";
  const factors = c.factors || {};

  let preview;
  if (c.preview_url) {
    preview = `<video class="phone-video" src="${esc(c.preview_url)}" controls playsinline preload="metadata"></video>`;
  } else if (c.preview_pending) {
    preview = `<div class="phone-empty"><span class="spinner"></span><span>Готовлю превью…</span></div>`;
  } else {
    preview = `<div class="phone-empty">
      <div class="play-ico">▶</div>
      <div>Превью ещё нет</div>
      <button type="button" class="btn small cyan" data-action="preview" data-id="${c.id}" ${busy ? "disabled" : ""}>Сделать превью</button>
    </div>`;
  }

  const previewLinks = [];
  if (c.export_web) previewLinks.push(`<a href="${esc(c.export_web)}" target="_blank" rel="noopener" data-export-file="${c.id}">готовый файл ↗</a>`);
  if (c.export_web) previewLinks.push(`<button type="button" class="link-btn desktop-only" data-action="open-folder" data-id="${c.id}">папка</button>`);
  if (c.render_mode) previewLinks.push(`<span>${esc(RENDER_MODE_LABELS[c.render_mode] || c.render_mode)}</span>`);

  const factorHTML = FACTOR_ORDER.map((key) => {
    const val = Number(factors[key] ?? 0);
    return `<div class="factor">
      <span class="fname">${FACTOR_LABELS[key] || key}</span>
      <div class="bar">${factorBar(val)}</div>
      <span class="fval">${Math.round(val)}</span>
    </div>`;
  }).join("");

  const reasons = (c.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
  const sdBits = [];
  sdBits.push(`<span class="sd">Итог <b>${c.score != null ? Number(c.score).toFixed(1) : "—"}</b></span>`);
  if (c.heuristic_score != null) sdBits.push(`<span class="sd">Эвристика <b>${Number(c.heuristic_score).toFixed(1)}</b></span>`);
  if (c.llm_score != null) sdBits.push(`<span class="sd">LLM <b>${Number(c.llm_score).toFixed(1)}</b></span>`);
  if (c.ml_score != null) sdBits.push(`<span class="sd">ML-ранкер <b>${Number(c.ml_score).toFixed(1)}</b></span>`);

  const text = c.text || "Речь не распознана — текста нет.";
  const pillSource = c.source_filename ? `<span class="pill" title="${esc(c.source_filename)}">${esc(truncate(c.source_filename, 26))}</span>` : "";

  /* Кнопки ревью */
  const btns = [];
  const dis = busy ? "disabled" : "";
  if (c.status === "candidate") {
    btns.push(`<button type="button" class="btn success" data-action="approve" data-id="${c.id}" ${dis}>Одобрить</button>`);
    btns.push(`<button type="button" class="btn danger" data-action="reject" data-id="${c.id}" ${dis}>Отклонить</button>`);
  } else if (c.status === "rejected") {
    btns.push(`<button type="button" class="btn success" data-action="approve" data-id="${c.id}" ${dis}>Одобрить</button>`);
    btns.push(`<button type="button" class="btn ghost" data-action="reopen" data-id="${c.id}" ${dis}>Вернуть в новые</button>`);
  } else if (c.status === "approved") {
    btns.push(`<button type="button" class="btn primary" data-action="export" data-id="${c.id}" ${dis}>${busy ? "Экспорт идёт…" : "Экспортировать 1080×1920"}</button>`);
    btns.push(`<button type="button" class="btn danger" data-action="reject" data-id="${c.id}" ${dis}>Отклонить</button>`);
  } else if (c.status === "exported") {
    btns.push(`<span class="hint">Файл отрендерен — загрузите его вручную и отметьте публикацию ниже.</span>`);
  } else if (c.status === "published") {
    btns.push(`<span class="hint">Клип опубликован. Внесите статистику ниже — она пойдёт в обучение ранкера.</span>`);
  }

  let extraBlock = "";
  if (c.status === "exported") extraBlock = nextStepHTML(c, busy);
  else if (c.status === "published") extraBlock = publishedHTML(c);

  const cues = c.subtitles || [];
  const shownCues = cues.slice(0, 6).map((cue) =>
    `<span class="sub-chunk" title="${esc(fmtCueTime(cue.start))}–${esc(fmtCueTime(cue.end))}"><i>${esc(fmtCueTime(cue.start))}</i>${esc(cue.text)}</span>`
  ).join("");
  const moreCues = cues.length > 6 ? `<span class="subs-more">ещё ${cues.length - 6}</span>` : "";
  const subsBlock = `<div class="subs-block">
    <div class="subs-head">
      <span class="subs-title">Субтитры <b>${cues.length}</b> <span class="badge-soft">${c.subtitles_custom ? "изменены вручную" : "авто"}</span></span>
      <button type="button" class="copy-btn" data-action="edit-subs" data-id="${c.id}" ${dis} title="Исправить текст и время фраз субтитров">Редактировать</button>
    </div>
    ${cues.length ? `<div class="subs-preview">${shownCues}${moreCues}</div>` : `<div class="subs-empty">Фраз нет — можно добавить свои в редакторе.</div>`}
    ${c.subtitles_custom && c.status === "published" ? `<div class="subs-note">Клип уже опубликован: правки затрагивают только превью и данные проекта.</div>` : ""}
  </div>`;

  return `<article class="card" data-status="${esc(c.status)}" data-id="${c.id}">
    <div class="preview-col">
      <div class="phone">
        <div class="score-badge ${v.cls}"><span class="num">${scoreNum}</span><span class="of">балл</span></div>
        ${preview}
      </div>
      <div class="preview-meta">#${c.id} · ${fmtTime(c.start)}–${fmtTime(c.end)} · ${fmtDur(c.duration)}</div>
      ${previewLinks.length ? `<div class="preview-links">${previewLinks.join(" ")}</div>` : ""}
    </div>
    <div class="info-col">
      <div class="pill-row">
        <span class="pill verdict-${v.cls}">${v.label}</span>
        <span class="pill st-${esc(c.status)}">${esc(STATUS_LABELS[c.status] || c.status)}</span>
        ${pillSource}
      </div>
      <div class="title-row">
        <input class="title-input" data-role="title" data-id="${c.id}" value="${esc(c.title)}" maxlength="160" title="Заголовок для YouTube: можно править, сохраняется при потере фокуса">
        <button type="button" class="copy-btn" data-action="copy-title" data-id="${c.id}" title="Скопировать заголовок вместе с хештегами">Копировать</button>
      </div>
      <div class="hashtags">${esc(c.hashtags)}</div>
      <div class="score-detail">${sdBits.join("")}</div>
      <div class="factors">${factorHTML}</div>
      <ul class="reasons">${reasons || "<li>Нет объяснений</li>"}</ul>
      <details class="transcript">
        <summary>Текст фрагмента и описание</summary>
        <p>${esc(text)}</p>
        <div class="actions" style="margin-top:6px">
          <button type="button" class="copy-btn" data-action="copy-desc" data-id="${c.id}">Копировать описание</button>
        </div>
      </details>
      ${subsBlock}
      <div class="actions">${btns.join("")}</div>
      ${extraBlock}
    </div>
  </article>`;
}

function filteredCandidates() {
  const data = state.data;
  if (!data) return [];
  let list = [...(data.candidates || [])];
  if (state.filter !== "all") list = list.filter((c) => c.status === state.filter);
  const q = state.search.trim().toLowerCase();
  if (q) {
    list = list.filter((c) => `${c.title} ${c.text} ${c.source_filename} ${c.hashtags}`.toLowerCase().includes(q));
  }
  const sorters = {
    score: (a, b) => (b.score ?? -1) - (a.score ?? -1) || a.id - b.id,
    score_asc: (a, b) => (a.score ?? 999) - (b.score ?? 999) || a.id - b.id,
    duration: (a, b) => (b.duration ?? 0) - (a.duration ?? 0),
    new: (a, b) => b.id - a.id,
  };
  list.sort(sorters[state.sort] || sorters.score);
  return list;
}

function renderCandidates() {
  const el = $("#candidates");
  if (!el || !state.data) return;
  const list = filteredCandidates();
  const total = (state.data.candidates || []).length;
  const hint = $("#reviewHint");
  if (hint) hint.textContent = total ? `${list.length} из ${total}` : "";
  if (!list.length) {
    let title = "Здесь пока пусто";
    let text = "По выбранному фильтру или поиску ничего нет.";
    if (!total) {
      title = "Кандидатов ещё нет";
      text = "Откройте вкладку «Источники» и загрузите видео (или укажите путь к файлу). Whisper распознает речь, алгоритм нарежет фрагменты, оценит виральность и подготовит вертикальные превью.";
    } else if (state.filter !== "all" || state.search.trim()) {
      title = "Ничего не найдено";
      text = "Попробуйте переключить вкладку или очистить поиск.";
    }
    el.innerHTML = `<div class="empty-state"><h3>${title}</h3><p>${text}</p></div>`;
    return;
  }
  el.innerHTML = list.map(cardHTML).join("");
}

/* ------------------------------------------------------------------ */
/* События                                                             */
/* ------------------------------------------------------------------ */
async function uploadFile(file) {
  if (!file || state.uploadBusy) return;
  if (!ensureDepsReady()) {
    const fi = $("#fileInput");
    if (fi) fi.value = "";
    return;
  }
  const opts = readClipOptions();
  if (!opts) {
    const fi = $("#fileInput");
    if (fi) fi.value = "";
    return;
  }
  state.uploadBusy = true;
  const dz = $("#dropzone");
  if (dz) dz.style.opacity = "0.6";
  toast(`Загружаю «${file.name}»…`, "", 120000);
  try {
    const fd = new FormData();
    fd.append("file", file, file.name);
    fd.append("clip_mode", opts.clip_mode);
    if (opts.clip_limit != null) fd.append("clip_limit", String(opts.clip_limit));
    const res = await api("/api/sources/upload", { method: "POST", body: fd });
    toast(`Файл загружен, анализ запущен (источник #${res.source_id})`, "ok", 5000);
  } catch (e) {
    toast(e.message || "Не удалось загрузить файл", "error", 9000);
  } finally {
    state.uploadBusy = false;
    if (dz) dz.style.opacity = "";
    const fi = $("#fileInput");
    if (fi) fi.value = "";
    await load(false);
  }
}

async function uploadUrl(rawUrl) {
  const url = extractUrl(rawUrl);
  if (!url) { toast("Укажите корректную ссылку на видео (http:// или https://)", "error", 6000); return; }
  if (!ensureDepsReady()) return;
  const opts = readClipOptions();
  if (!opts) return;
  try {
    const res = await api("/api/sources/url", { method: "POST", body: { url, ...opts } });
    toast("Скачивание видео началось — прогресс в плашке сверху", "ok", 6000);
    const inp = $("#pathInput");
    if (inp) inp.value = "";
    await load(false);
  } catch (e) {
    toast(e.message || "Не удалось начать скачивание", "error", 9000);
  }
}

async function addPath(rawPath) {
  const path = String(rawPath || "").trim().replace(/^"|"$/g, "");
  if (!path) { toast("Укажите путь к видеофайлу на этом компьютере или ссылку на видео", "error"); return; }
  const url = extractUrl(path);
  if (url) { await uploadUrl(url); return; }
  if (!ensureDepsReady()) return;
  const opts = readClipOptions();
  if (!opts) return;
  const btn = $("#addPathBtn");
  if (btn) btn.disabled = true;
  try {
    const res = await api("/api/sources/add", { method: "POST", body: { path, ...opts } });
    toast(`Источник добавлен, анализ запущен (#${res.source_id})`, "ok", 5000);
    const inp = $("#pathInput");
    if (inp) inp.value = "";
  } catch (e) {
    toast(e.message || "Не удалось добавить файл", "error", 9000);
  } finally {
    if (btn) btn.disabled = false;
    await load(false);
  }
}

async function addByPath() {
  const inp = $("#pathInput");
  await addPath(inp?.value || "");
}

/* В настольном окне клик по зоне загрузки открывает системный диалог выбора файла. */
async function pickVideoNative() {
  if (!ensureDepsReady()) return;
  const dapi = desktop.api();
  if (!dapi || typeof dapi.choose_video !== "function") { $("#fileInput")?.click(); return; }
  try {
    const res = await dapi.choose_video();
    if (res && res.path) {
      const name = String(res.path).split(/[\\/]/).pop();
      toast(`Выбран файл: ${name}`, "", 3000);
      await addPath(res.path);
    } else if (res && res.ok === false) {
      toast(res.error || "Не удалось открыть диалог выбора файла", "error", 8000);
    }
  } catch (e) {
    toast("Не удалось открыть диалог выбора файла", "error", 8000);
  }
}

function bindStaticEvents() {
  const fileInput = $("#fileInput");
  const dz = $("#dropzone");
  if (dz && fileInput) {
    dz.addEventListener("click", () => {
      if (desktop.active) { pickVideoNative(); return; }
      fileInput.click();
    });
    fileInput.addEventListener("change", () => {
      const f = fileInput.files && fileInput.files[0];
      if (f) uploadFile(f);
    });
    ["dragenter", "dragover"].forEach((evt) => dz.addEventListener(evt, (e) => {
      e.preventDefault(); e.stopPropagation(); dz.classList.add("dragover");
    }));
    ["dragleave", "drop"].forEach((evt) => dz.addEventListener(evt, (e) => {
      e.preventDefault(); e.stopPropagation(); dz.classList.remove("dragover");
    }));
    dz.addEventListener("drop", (e) => {
      const dt = e.dataTransfer;
      const f = dt && dt.files && dt.files[0];
      if (f) { uploadFile(f); return; }
      const url = extractUrl(dt ? (dt.getData("text/uri-list") || dt.getData("text/plain")) : "");
      if (url) uploadUrl(url);
    });
  }

  /* Перетаскивание файла или ссылки в любое место окна (включая настольное WebView2) */
  window.addEventListener("dragover", (e) => {
    const types = Array.from((e.dataTransfer && e.dataTransfer.types) || []);
    if (types.includes("Files") || types.includes("text/uri-list") || types.includes("text/plain")) e.preventDefault();
  });
  window.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    const files = dt && dt.files;
    if (files && files.length) {
      e.preventDefault();
      uploadFile(files[0]);
      return;
    }
    const url = extractUrl(dt ? (dt.getData("text/uri-list") || dt.getData("text/plain")) : "");
    if (url) {
      e.preventDefault();
      uploadUrl(url);
    }
  });

  const addBtn = $("#addPathBtn");
  if (addBtn) addBtn.addEventListener("click", addByPath);
  const pathInput = $("#pathInput");
  if (pathInput) pathInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); addByPath(); }
  });
  const clipMode = $("#clipMode");
  if (clipMode) clipMode.addEventListener("change", syncClipControls);
  const clipCount = $("#clipCount");
  if (clipCount) clipCount.addEventListener("input", () => {
    const max = Math.max(1, Number(state.data?.config?.clip_limit_max) || 100);
    const raw = clipCount.value.trim();
    const n = Number(raw);
    clipCount.classList.toggle("invalid", !!raw && (!Number.isInteger(n) || n < 1 || n > max));
  });

  const search = $("#searchInput");
  if (search) search.addEventListener("input", () => {
    state.search = search.value || "";
    renderCandidates();
  });
  const sort = $("#sortSelect");
  if (sort) sort.addEventListener("change", () => {
    state.sort = sort.value;
    renderCandidates();
  });
  const refresh = $("#refreshBtn");
  if (refresh) refresh.addEventListener("click", () => load(true));

  /* Настройки */
  const settingsForm = $("#settingsForm");
  if (settingsForm) {
    const markSettingsDirty = () => {
      if (state.settingsSaving) return;
      state.settingsDirty = true;
      const hint = $("#settingsSaveHint");
      if (hint) hint.textContent = "Есть несохранённые изменения";
    };
    settingsForm.addEventListener("input", markSettingsDirty);
    settingsForm.addEventListener("change", markSettingsDirty);
    settingsForm.addEventListener("submit", saveSettings);
    const resetBtn = $("#resetSettingsBtn");
    if (resetBtn) resetBtn.addEventListener("click", resetSettings);
    const ytCheck = $("#checkYtdlpBtn");
    if (ytCheck) ytCheck.addEventListener("click", async () => {
      const hint = $("#ytdlpHint");
      if (hint) hint.textContent = "спрашиваю PyPI…";
      await loadYtdlpStatus(true);
      if (hint) hint.textContent = "проверено";
    });
    const ytUpd = $("#updateYtdlpBtn");
    if (ytUpd) ytUpd.addEventListener("click", updateYtdlp);
  }

  /* Вкладки разделов */
  const mainTabs = $("#mainTabs");
  if (mainTabs) mainTabs.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-section]");
    if (!btn) return;
    setSection(btn.dataset.section || "review");
  });

  /* Модальное подтверждение */
  const modal = $("#modal");
  if (modal) {
    $("#modalCancel").addEventListener("click", () => closeModal(false));
    $("#modalOk").addEventListener("click", () => closeModal(true));
    modal.addEventListener("click", (ev) => { if (ev.target === modal) closeModal(false); });
  }
  /* Диалог зависимостей (ffmpeg + Whisper) */
  const depsModal = $("#depsModal");
  if (depsModal) {
    $("#depsLater").addEventListener("click", () => closeDepsModal());
    $("#depsInstall").addEventListener("click", startDepsInstall);
    $("#depsRecheck").addEventListener("click", () => checkDeps({ openIfMissing: true, explicit: true }));
    depsModal.addEventListener("change", (ev) => {
      if (ev.target.closest(".deps-check")) syncDepsInstallBtn();
    });
    depsModal.addEventListener("click", (ev) => { if (ev.target === depsModal) closeDepsModal(); });
  }
  /* Редактор субтитров */
  const subsModal = $("#subsModal");
  if (subsModal) {
    $("#subsCancel").addEventListener("click", () => closeSubsModal());
    $("#subsAdd").addEventListener("click", addSubsCue);
    $("#subsResetAuto").addEventListener("click", resetSubsAuto);
    $("#subsSave").addEventListener("click", saveSubsEditor);
    subsModal.addEventListener("input", (ev) => {
      if (ev.target.closest(".subs-row")) {
        if (state.subsEdit) state.subsEdit.resetAuto = false;
        hideSubsError();
      }
    });
    subsModal.addEventListener("click", (ev) => {
      if (ev.target === subsModal) { closeSubsModal(); return; }
      const del = ev.target.closest("[data-subs-del]");
      if (del) deleteSubsCue(Number(del.dataset.subsDel));
    });
  }
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape") return;
    if (state.modalResolve) closeModal(false);
    else if (subsModal && !subsModal.hidden) closeSubsModal();
    else if (depsModal && !depsModal.hidden) closeDepsModal();
  });

  document.addEventListener("click", async (ev) => {
    const tab = ev.target.closest("[data-filter]");
    if (tab) {
      state.filter = tab.dataset.filter || "all";
      renderTabs();
      renderCandidates();
      return;
    }
    const link = ev.target.closest("a[target='_blank']");
    if (link && desktop.active) {
      ev.preventDefault();
      const dapi = desktop.api();
      try {
        let res = null;
        if (link.dataset.externalUrl) {
          res = await dapi.open_external(link.dataset.externalUrl);
        } else if (link.dataset.exportFile) {
          res = await dapi.open_export_file(Number(link.dataset.exportFile));
        } else {
          const href = link.getAttribute("href") || "";
          if (/^https?:\/\//i.test(href)) res = await dapi.open_external(href);
          else { window.location.href = href; return; }
        }
        if (res && res.ok === false) toast(res.error || "Не удалось открыть", "error", 8000);
      } catch (e) {
        toast("Не удалось открыть ссылку", "error", 8000);
      }
      return;
    }
    const btn = ev.target.closest("[data-action]");
    if (!btn || btn.disabled) return;
    const action = btn.dataset.action;
    const id = Number(btn.dataset.id || 0);
    try {
      if (action === "check-deps") {
        await checkDeps({ openIfMissing: true, explicit: true });
      } else if (action === "preview") {
        await api(`/api/candidates/${id}/preview`, { method: "POST" });
        toast("Превью поставлено в очередь", "ok");
        await load();
      } else if (action === "approve" || action === "reject" || action === "reopen") {
        const st = action === "approve" ? "approved" : action === "reject" ? "rejected" : "candidate";
        await api(`/api/candidates/${id}`, { method: "PATCH", body: { status: st } });
        await load();
      } else if (action === "export") {
        await api(`/api/candidates/${id}/export`, { method: "POST" });
        toast("Экспорт запущен: рендер 1080×1920", "ok");
        await load();
      } else if (action === "train") {
        await api("/api/ranker/train", { method: "POST" });
        toast("Обучение ранкера запущено", "ok");
        await load();
      } else if (action === "reanalyze") {
        await api(`/api/sources/${id}/reanalyze`, { method: "POST" });
        toast("Повторный анализ запущен", "ok");
        await load();
      } else if (action === "save-project") {
        const src = (state.data?.sources || []).find((s) => s.id === id);
        if (!src || state.savingId) return;
        if (src.status !== "ready") { toast("Проект ещё не готов к сохранению", "error"); return; }
        const cands = (state.data?.candidates || []).filter((c) => c.source_id === id);
        const exported = cands.filter((c) => c.status === "exported" || c.status === "published").length;
        const canInclude = Number(src.source_size_bytes) > 0;
        const dialog = await confirmDialog({
          title: `Сохранить проект #${src.id} в ZIP?`,
          text: `В архив попадут данные источника «${src.filename}», ${cands.length} кандидатов со статусами, оценками и объяснениями`
            + (exported ? `, а также экспортированные клипы (${exported} шт.) с заголовками и описаниями.` : ".")
            + (canInclude ? "" : "\nИсходный видеофайл сейчас недоступен на диске — он не будет включён."),
          okLabel: "Сохранить ZIP",
          danger: false,
          checkLabel: canInclude ? `Включить исходное видео (${fmtBytes(src.source_size_bytes)})` : null,
          checkChecked: canInclude,
        });
        if (!dialog || !dialog.ok) return;
        const includeSource = !!(canInclude && dialog.checked);
        let dest = null;
        if (desktop.active && typeof desktop.api()?.choose_save_path === "function") {
          let picked;
          try {
            picked = await desktop.api().choose_save_path(defaultProjectFilename(src));
          } catch (e) {
            toast("Не удалось открыть диалог сохранения", "error", 8000);
            return;
          }
          if (picked && picked.ok === false) {
            toast(picked.error || "Не удалось открыть диалог сохранения", "error", 8000);
            return;
          }
          if (!picked || !picked.path) return; // пользователь отменил диалог
          dest = picked.path;
        }
        state.savingId = id;
        renderSources();
        try {
          const out = await api(`/api/sources/${id}/save`, {
            method: "POST",
            body: { dest, include_source: includeSource },
          });
          if (!dest && out.download_url) {
            const a = document.createElement("a");
            a.href = out.download_url;
            a.download = out.filename || "";
            document.body.appendChild(a);
            a.click();
            a.remove();
          }
          toast(`Проект сохранён: ${out.path} (${fmtBytes(out.size_bytes)})`, "ok", 9000);
        } finally {
          state.savingId = null;
          await load(false);
        }
      } else if (action === "delete-source") {
        const src = (state.data?.sources || []).find((s) => s.id === id);
        if (!src) return;
        if (Number(src.published_count || 0) > 0) {
          toast("Нельзя удалить проект с опубликованными клипами — их статистика нужна ранкеру.", "error", 8000);
          return;
        }
        const n = Number(src.candidates_count || 0);
        const ok = await confirmDialog({
          title: `Удалить проект #${src.id}?`,
          text: `Видео «${src.filename}», все его кандидаты (${n} шт.), превью, рендеры и экспортированные копии будут удалены из программы и с диска без возможности восстановления. Исходный видеофайл на диске не удаляется. Сохранённые ZIP-архивы проекта остаются.`,
          okLabel: "Удалить проект",
        });
        if (!ok) return;
        await api(`/api/sources/${id}`, { method: "DELETE" });
        toast(`Проект #${id} удалён`, "ok");
        await load();
      } else if (action === "copy-title") {
        const c = findCandidate(id);
        if (c) await copyText(`${c.title} ${c.hashtags}`.trim(), "Заголовок с хештегами скопирован");
      } else if (action === "copy-desc") {
        const c = findCandidate(id);
        if (c) await copyText(c.description || c.text, "Описание скопировано");
      } else if (action === "open-folder") {
        const dapi = desktop.api();
        if (!dapi) { toast("Открытие папки доступно только в настольном приложении", "error"); return; }
        const res = await dapi.open_export_folder(id);
        if (res && res.ok === false) toast(res.error || "Не удалось открыть папку", "error", 8000);
      } else if (action === "edit-subs") {
        await openSubsEditor(id);
      } else if (action === "copy-path") {
        const c = findCandidate(id);
        if (c) await copyText(c.export_abs, "Путь к файлу скопирован");
      }
    } catch (e) {
      toast(e.message || String(e), "error", 8000);
      await load(false);
    }
  });

  document.addEventListener("change", async (ev) => {
    const inp = ev.target.closest('[data-role="title"]');
    if (!inp) return;
    const id = Number(inp.dataset.id);
    const c = findCandidate(id);
    if (!c) return;
    const val = inp.value.trim();
    if (!val) { inp.value = c.title; toast("Заголовок не может быть пустым", "error"); return; }
    if (val === c.title) return;
    try {
      await api(`/api/candidates/${id}`, { method: "PATCH", body: { title: val } });
      toast("Заголовок сохранён (описание обновлено)", "ok");
      await load(false);
    } catch (e) {
      toast(e.message || "Не удалось сохранить заголовок", "error");
      inp.value = c.title;
    }
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.target && ev.target.matches && ev.target.matches('[data-role="title"]') && ev.key === "Enter") {
      ev.preventDefault();
      ev.target.blur();
    }
  });

  document.addEventListener("submit", async (ev) => {
    const pubForm = ev.target.closest(".publish-form");
    if (pubForm) {
      ev.preventDefault();
      const id = Number(pubForm.dataset.id);
      const fd = new FormData(pubForm);
      try {
        await api(`/api/candidates/${id}/publish`, {
          method: "POST",
          body: { published_at: fd.get("published_at") || null, url: fd.get("url") || null },
        });
        toast("Клип отмечен опубликованным. Внесите статистику после 72 часов.", "ok", 5500);
        await load();
      } catch (e) {
        toast(e.message || "Не удалось отметить публикацию", "error", 8000);
      }
      return;
    }
    const statsForm = ev.target.closest(".stats-form");
    if (statsForm) {
      ev.preventDefault();
      const id = Number(statsForm.dataset.id);
      const fd = new FormData(statsForm);
      const body = {};
      try {
        for (const [k, raw] of fd.entries()) {
          const s = String(raw).trim();
          if (s === "") { body[k] = null; continue; }
          const num = Number(s.replace(",", "."));
          if (!Number.isFinite(num) || num < 0) throw new Error(`Некорректное значение в поле «${k}»`);
          body[k] = k === "avg_view_pct" ? num : Math.round(num);
        }
        const res = await api(`/api/candidates/${id}/stats`, { method: "PUT", body });
        const o = res.outcome;
        toast(o && o.percentile != null
          ? `Статистика сохранена. Факт: ${Math.round(o.percentile)}-й перцентиль канала`
          : "Статистика сохранена", "ok", 5500);
        await load(false);
      } catch (e) {
        toast(e.message || "Не удалось сохранить статистику", "error", 8000);
      }
    }
  });
}

async function init() {
  markDesktop();
  bindStaticEvents();
  syncClipControls();
  await load();
  await loadSettings(false);
  await checkDeps({ openIfMissing: true });
  setInterval(poll, 1700);
  setTimeout(markDesktop, 700);
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
