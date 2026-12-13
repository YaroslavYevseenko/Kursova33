// Головний модуль: маршрутизація, головна сторінка, створення онтології, перелік онтологій
import { api } from './api.js';
import { initEditor, openOntology, currentOntologyId } from './editor.js';
import { $, $$, h, safeLink, toast, fmtDate, confirmDialog, modalForm, closeModal } from './ui.js';

const state = { providers: [], defaultProvider: null, results: [], lastQuery: '', job: null, pollTimer: null };

// ------------------------------------------------------------------ routing
function route() {
  closeModal(); // BUG-011: діалог попередньої сторінки не повинен «переживати» навігацію
  const hash = location.hash || '#/home';
  const [, view, arg] = hash.match(/^#\/([a-z]+)\/?(.*)$/) || [null, 'home', ''];
  $$('.view').forEach(v => { v.hidden = true; });
  $$('.mainnav a').forEach(a => a.classList.toggle('active', a.dataset.nav === view));
  if (view === 'editor') {
    const id = arg || currentOntologyId();
    if (!id) { location.hash = '#/ontologies'; return; }
    $('#view-editor').hidden = false;
    $('#nav-editor').hidden = false;
    $('#nav-editor').href = `#/editor/${id}`;
    if (id !== currentOntologyId() || arg) openOntology(id);
    return;
  }
  const el = $(`#view-${view}`) || $('#view-home');
  el.hidden = false;
  if (view === 'home' || !$(`#view-${view}`)) loadRecent();
  if (view === 'ontologies') loadList();
  if (view === 'new') { if (arg) { $('#q').value = decodeURIComponent(arg); } $('#q').focus(); }
}

// ------------------------------------------------------------------ providers
async function loadProviders() {
  try {
    const p = await api.providers();
    state.providers = p.providers; state.defaultProvider = p.default;
    const sel = $('#provider'); sel.replaceChildren();
    for (const pr of p.providers) {
      const label = pr.display_name + (pr.configured ? '' : ' — не налаштовано');
      sel.append(h('option', { value: pr.name, text: label, selected: pr.name === p.default }));
    }
    const def = p.providers.find(x => x.name === p.default);
    const chip = $('#provider-status');
    if (def && def.configured && !def.is_test_provider) { chip.textContent = `Пошук: ${def.display_name}`; chip.className = 'chip ok'; }
    else { chip.textContent = 'Веб-пошук не налаштовано (API-ключ)'; chip.className = 'chip warn';
      chip.title = 'Додайте SERPER_API_KEY (або BRAVE_API_KEY) у файл src/.env. Доступний тестовий режим.'; }
    updateTestNote();
  } catch (e) { toast(e.message, 'err'); }
}

// NLP: повідомлення, якщо потрібні моделі spaCy (ONTO_NLP_MODEL_SIZE=lg) не встановлено і використано sm
async function checkNlpModels() {
  try {
    const hl = await api.health();
    if (hl.nlp && hl.nlp.fallback) toast(`Моделі NLP: ${hl.nlp.notes.join('; ')}`, 'warn');
  } catch (e) { /* стан сервера показують інші запити */ }
}

function updateTestNote() {
  const pr = state.providers.find(p => p.name === $('#provider').value);
  $('#test-mode-note').hidden = !(pr && pr.is_test_provider);
  if (pr) $('#num').querySelectorAll('option').forEach(o => { o.disabled = Number(o.value) > pr.max_results; });
}

// ------------------------------------------------------------------ home
async function loadRecent() {
  const box = $('#home-recent');
  try {
    const list = (await api.list()).slice(0, 6);
    box.replaceChildren();
    if (!list.length) { box.append(h('div', { class: 'empty', text: 'Ще немає збережених онтологій.' })); return; }
    for (const o of list) box.append(h('div', { class: 'recent', onclick: () => { location.hash = `#/editor/${o.id}`; } },
      h('b', { text: o.name }), o.is_test_data ? h('span', { class: 'chip warn', text: 'ТЕСТ' }) : null,
      h('div', { class: 'muted small', text: `${o.individuals} індивідів · ${o.relations} відношень · ${fmtDate(o.updated_at)}` })));
  } catch (e) { box.replaceChildren(h('div', { class: 'notice err', text: e.message })); }
}

// ------------------------------------------------------------------ new ontology: params
function readParams() {
  const q = $('#q').value.trim();
  const err = $('#q-error');
  err.textContent = ''; $('#q').classList.remove('invalid');
  if (!q) { err.textContent = 'Введіть ключове слово або пошуковий запит'; $('#q').classList.add('invalid'); $('#q').focus(); return null; }
  if (q.length < 2) { err.textContent = 'Запит занадто короткий (мінімум 2 символи)'; $('#q').classList.add('invalid'); return null; }
  const maxInd = Number($('#max-ind').value);
  if (!Number.isInteger(maxInd) || maxInd < 5 || maxInd > 500) { toast('Макс. індивідів: ціле число від 5 до 500', 'err'); return null; }
  return {
    query: q, provider: $('#provider').value || null, num_results: Number($('#num').value),
    language: $('#lang').value || null, name: $('#ont-name').value.trim() || null, max_individuals: maxInd,
    include_associative: $('#assoc').checked,
    exclude_domains: $('#exclude').value.split(',').map(s => s.trim()).filter(Boolean),
  };
}

async function doSearch(e) {
  e.preventDefault();
  const p = readParams(); if (!p) return;
  const btn = $('#btn-search'); btn.disabled = true; btn.textContent = 'Пошук…';
  try {
    const r = await api.search({ query: p.query, num_results: p.num_results, provider: p.provider, language: p.language, exclude_domains: p.exclude_domains });
    state.results = r.results; state.lastQuery = p.query;
    renderResults(r);
    if (!r.results.length) toast('Пошук не дав результатів. Спробуйте інший запит.', 'warn');
  } catch (err) {
    toast(err.message, 'err');
    $('#results').replaceChildren(); $('#results-tools').hidden = true;
    $('#results-empty').hidden = false; $('#results-empty').textContent = err.message;
  } finally { btn.disabled = false; btn.textContent = 'Знайти джерела'; }
}

function renderResults(r) {
  const ul = $('#results'); ul.replaceChildren();
  $('#results-empty').hidden = r.results.length > 0;
  $('#results-empty').textContent = 'За запитом нічого не знайдено.';
  $('#results-tools').hidden = !r.results.length;
  r.results.forEach((it, idx) => {
    const cb = h('input', { type: 'checkbox', checked: !it.excluded_reason, disabled: !!it.excluded_reason, dataset: { idx } });
    cb.addEventListener('change', updateSelCount);
    ul.append(h('li', { class: 'result' + (it.excluded_reason ? ' excluded' : '') }, cb,
      h('div', {}, h('div', { class: 'r-title', text: `${it.rank}. ${it.title || '(без заголовка)'}` }),
        h('div', { class: 'r-url' }, safeLink(it.url)),
        it.snippet ? h('div', { class: 'r-snippet', text: it.snippet }) : null,
        it.excluded_reason ? h('div', { class: 'r-flag', text: `Не аналізується: ${it.excluded_reason}` }) : null,
        it.is_test_data ? h('div', { class: 'r-flag', text: 'Тестовий документ (локальний корпус)' }) : null)));
  });
  updateSelCount();
}

function selected() { return $$('#results input[type=checkbox]:checked').map(cb => state.results[Number(cb.dataset.idx)]); }
function updateSelCount() { $('#sel-count').textContent = selected().length; }

// ------------------------------------------------------------------ new ontology: analysis job
async function startAnalysis(useSelected) {
  const p = readParams(); if (!p) return;
  const body = { ...p };
  if (useSelected) {
    const sel = selected();
    if (!sel.length) { toast('Оберіть хоча б одне джерело', 'warn'); return; }
    if (state.lastQuery && state.lastQuery !== p.query) toast('Запит змінено після пошуку — аналізуються обрані джерела попереднього пошуку', 'warn');
    body.sources = sel.map(s => ({ url: s.url, title: s.title, snippet: s.snippet, rank: s.rank, provider: s.provider, is_test_data: s.is_test_data }));
  }
  $$('#btn-auto, #btn-analyze-selected, #btn-search').forEach(b => { b.disabled = true; });
  try {
    const job = await api.startAnalysis(body);
    showJob(job);
    pollJob(job.id);
  } catch (e) {
    toast(e.message, 'err');
    $$('#btn-auto, #btn-analyze-selected, #btn-search').forEach(b => { b.disabled = false; });
  }
}

function showJob(job) {
  const card = $('#job-card'); card.hidden = false;
  card.scrollIntoView({ behavior: 'smooth', block: 'start' });
  $('#job-result').replaceChildren();
  renderJob(job);
}

function renderJob(job) {
  state.job = job;
  $('#job-bar').style.width = `${job.progress}%`;
  $('#job-card .progress').setAttribute('aria-valuenow', job.progress);
  $('#job-pct').textContent = `${job.progress}%`;
  const statusText = { queued: 'У черзі…', running: job.stage_label || 'Виконується…', completed: 'Онтологію сформовано', failed: 'Помилка', cancelled: 'Скасовано' };
  $('#job-stage').textContent = statusText[job.status] || job.status;
  const idx = job.stages.findIndex(s => s.id === job.stage);
  $('#job-stages').replaceChildren(...job.stages.map((s, i) => h('li', {
    class: job.status === 'completed' || i < idx ? 'done' : i === idx ? (job.status === 'failed' ? 'failed' : 'current') : '', text: s.label })));
  $('#job-log').replaceChildren(...job.log.map(l => h('li', { class: l.level, text: `${new Date(l.time).toLocaleTimeString('uk-UA')}  ${l.message}` })));
  $('#job-log').scrollTop = 1e9;
  $('#btn-cancel').hidden = !['queued', 'running'].includes(job.status);
}

function pollJob(id) {
  clearTimeout(state.pollTimer);
  const tick = async () => {
    let job;
    try { job = await api.job(id); } catch (e) { toast(e.message, 'err'); state.pollTimer = setTimeout(tick, 2000); return; }
    renderJob(job);
    if (['queued', 'running'].includes(job.status)) { state.pollTimer = setTimeout(tick, 700); return; }
    $$('#btn-auto, #btn-analyze-selected, #btn-search').forEach(b => { b.disabled = false; });
    finishJob(job);
  };
  tick();
}

function finishJob(job) {
  const box = $('#job-result'); box.replaceChildren();
  if (job.status === 'completed') {
    const s = job.result.stats;
    if (job.result.is_test_data) box.append(h('div', { class: 'notice warn', text: 'Онтологію побудовано з ТЕСТОВОГО корпусу (не з результатів веб-пошуку).' }));
    box.append(h('div', { class: 'stats' }, [
      ['Джерел оброблено', `${s.documents_ok} / ${s.documents_total}`], ['Індивідів', s.individuals], ['Некласифіковано', s.unclassified],
      ['Класів', s.classes], ['Семантичних відношень', s.semantic_relations], ['Асоціативних зв\'язків', s.associative_relations],
    ].map(([k, v]) => h('div', { class: 'stat' }, h('b', { text: String(v) }), h('span', { class: 'muted', text: k })))));
    if (s.individuals_dropped_by_limit) box.append(h('div', { class: 'notice warn', text: `${s.individuals_dropped_by_limit} менш значущих кандидатів не включено через обмеження «Макс. індивідів»` +
      (s.relations_dropped ? `; через це втрачено відношень: ${s.semantic_relations_dropped ?? 0} семантичних, ${s.associative_relations_dropped ?? 0} асоціативних.` : '.') }));
    box.append(h('button', { class: 'btn primary', text: 'Відкрити онтологію в редакторі', onclick: () => { location.hash = `#/editor/${job.result.ontology_id}`; } }));
    toast('Онтологію сформовано та збережено', 'ok');
  } else if (job.status === 'failed') {
    const err = job.error || {};
    const n = h('div', { class: 'notice err' }, h('b', { text: 'Не вдалося сформувати онтологію. ' }), err.message || '');
    if (err.details && err.details.failed) n.append(h('ul', {}, err.details.failed.slice(0, 10).map(f => h('li', { text: `${f.url}: ${f.error}` }))));
    box.append(n);
  } else if (job.status === 'cancelled') {
    box.append(h('div', { class: 'notice warn', text: 'Операцію скасовано.' }));
  }
}

// ------------------------------------------------------------------ list
let listCache = [];
async function loadList() {
  try { listCache = await api.list(); renderList(); } catch (e) { toast(e.message, 'err'); }
}

function renderList() {
  const q = $('#ont-filter').value.trim().toLowerCase();
  const rows = listCache.filter(o => !q || o.name.toLowerCase().includes(q) || (o.query || '').toLowerCase().includes(q));
  const tb = $('#ont-table tbody'); tb.replaceChildren();
  $('#ont-empty').hidden = listCache.length > 0;
  $('#ont-table').hidden = !listCache.length;
  for (const o of rows) {
    tb.append(h('tr', {},
      h('td', {}, h('span', { class: 'name-link', text: o.name, onclick: () => { location.hash = `#/editor/${o.id}`; } }),
        o.is_test_data ? h('span', { class: 'chip warn', text: 'ТЕСТ', style: { marginLeft: '6px' } }) : null),
      h('td', { class: 'muted', text: o.query || '—' }),
      h('td', { class: 'num', text: o.classes }), h('td', { class: 'num', text: o.individuals }),
      h('td', { class: 'num', text: o.relations }), h('td', { class: 'num', text: o.sources }),
      h('td', { class: 'muted small', text: fmtDate(o.updated_at) }),
      h('td', {}, h('div', { class: 'btn-row', style: { marginTop: 0 } },
        h('button', { class: 'btn small', text: 'Відкрити', onclick: () => { location.hash = `#/editor/${o.id}`; } }),
        h('button', { class: 'btn small danger', text: 'Видалити', onclick: () => removeOntology(o) })))));
  }
}

async function removeOntology(o) {
  if (!await confirmDialog('Видалити онтологію?', `Онтологію «${o.name}» буде остаточно видалено з бази даних разом з усіма класами, індивідами, відношеннями та джерелами.`)) return;
  try { await api.remove(o.id); toast('Онтологію видалено', 'ok'); loadList(); } catch (e) { toast(e.message, 'err'); }
}

async function newEmpty() {
  const v = await modalForm('Нова порожня онтологія', [
    { name: 'name', label: 'Назва', required: true }, { name: 'description', label: 'Опис', type: 'textarea' }], 'Створити');
  if (!v) return;
  try { const r = await api.create(v); location.hash = `#/editor/${r.id}`; } catch (e) { toast(e.message, 'err'); }
}

async function importFile(e) {
  const f = e.target.files[0]; e.target.value = '';
  if (!f) return;
  try { const r = await api.importFile(f); toast('Онтологію імпортовано', 'ok'); location.hash = `#/editor/${r.id}`; }
  catch (err) { toast(err.message, 'err'); }
}

// ------------------------------------------------------------------ init
async function init() {
  let vocab = { classes: [], relations: [] };
  try { vocab = await api.vocabulary(); } catch (e) { toast(e.message, 'err'); }
  await initEditor(vocab);
  $('#home-form').addEventListener('submit', (e) => { e.preventDefault(); const q = $('#home-query').value.trim();
    location.hash = `#/new/${encodeURIComponent(q)}`; });
  $('#search-form').addEventListener('submit', doSearch);
  $('#btn-auto').addEventListener('click', () => startAnalysis(false));
  $('#btn-analyze-selected').addEventListener('click', () => startAnalysis(true));
  $('#sel-all').addEventListener('change', (e) => { $$('#results input[type=checkbox]:not(:disabled)').forEach(cb => { cb.checked = e.target.checked; }); updateSelCount(); });
  $('#btn-cancel').addEventListener('click', async () => { if (state.job) { try { await api.cancelJob(state.job.id); } catch (e) { toast(e.message, 'err'); } } });
  $('#provider').addEventListener('change', updateTestNote);
  $('#q').addEventListener('input', () => { $('#q-error').textContent = ''; $('#q').classList.remove('invalid'); });
  $('#ont-filter').addEventListener('input', renderList);
  $('#btn-new-empty').addEventListener('click', newEmpty);
  $('#import-file').addEventListener('change', importFile);
  window.addEventListener('hashchange', route);
  await loadProviders();
  checkNlpModels();
  route();
}

init();
