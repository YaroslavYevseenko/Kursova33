// Редактор онтології: граф, списки елементів, панель властивостей, редагування, експорт
import { api } from './api.js';
import { OntologyGraph, UNCLASSIFIED } from './graph.js';
import { $, $$, h, safeLink, toast, fmtDate, modalForm, confirmDialog } from './ui.js';

const S = { ont: null, vocab: null, graph: null, tab: 'individuals', sel: { kind: null, id: null } };
const GRAY = '#94a3b8';

const ind = (id) => S.ont.individuals.find(i => i.id === id);
const cls = (id) => S.ont.classes.find(c => c.id === id);
const src = (id) => S.ont.sources.find(s => s.id === id);
const rel = (id) => S.ont.relations.find(r => r.id === id);
const relText = (r) => `${ind(r.subject_id)?.label ?? '?'} → ${r.predicate} → ${ind(r.object_id)?.label ?? '?'}`;

function handleError(e) { toast(e.message || String(e), 'err'); }

export async function initEditor(vocab) {
  S.vocab = vocab;
  S.graph = new OntologyGraph($('#cy'), { onSelect: (kind, id) => select(kind, id, false) });
  window.ontoGraph = S.graph; // доступ для автоматизованих e2e-тестів та налагодження
  $$('.tab').forEach(t => t.addEventListener('click', () => { S.tab = t.dataset.tab; renderSide(); }));
  $('#side-filter').addEventListener('input', renderSide);
  $('#btn-add').addEventListener('click', addElement);
  $('#layout').addEventListener('change', (e) => S.graph.layout(e.target.value));
  $('#show-assoc').addEventListener('change', (e) => S.graph.setOption('showAssoc', e.target.checked));
  $('#show-classes').addEventListener('change', (e) => { S.graph.setOption('showClasses', e.target.checked); S.graph.layout($('#layout').value); });
  $('#show-isolated').addEventListener('change', (e) => S.graph.setOption('showIsolated', e.target.checked));
  $('#zoom-in').addEventListener('click', () => S.graph.zoom(1.25));
  $('#zoom-out').addEventListener('click', () => S.graph.zoom(0.8));
  $('#zoom-fit').addEventListener('click', () => S.graph.fit());
  let t; $('#graph-search').addEventListener('input', (e) => { clearTimeout(t); t = setTimeout(() => {
    const n = S.graph.search(e.target.value); if (e.target.value && !n) toast('Індивідів не знайдено', 'warn'); }, 250); });
  $('#btn-save').addEventListener('click', saveMeta);
  $('#ed-name').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); saveMeta(); } });
  $('#btn-copy').addEventListener('click', saveCopy);
  $('#btn-validate').addEventListener('click', validate);
  $('#btn-export').addEventListener('click', (e) => { e.stopPropagation(); $('#export-menu').hidden = !$('#export-menu').hidden; });
  document.addEventListener('click', () => { $('#export-menu').hidden = true; });
  $$('#export-menu button').forEach(b => b.addEventListener('click', () => exportAs(b.dataset.fmt)));
}

export async function openOntology(id) {
  try {
    S.ont = await api.get(id);
  } catch (e) { handleError(e); location.hash = '#/ontologies'; return; }
  S.sel = { kind: null, id: null };
  S.graph.hiddenClasses.clear();
  // AUD-010: якщо ізольованих індивідів понад 30 %, типово показуємо лише зв'язану частину графа
  const linked = new Set(S.ont.relations.flatMap(r => [r.subject_id, r.object_id]));
  const isolated = S.ont.individuals.filter(i => !linked.has(i.id)).length;
  const hideIsolated = S.ont.individuals.length > 0 && linked.size > 0 && isolated / S.ont.individuals.length > 0.3;
  $('#show-isolated').checked = !hideIsolated;
  S.graph.opts.showIsolated = !hideIsolated;
  if (hideIsolated) toast(`Приховано ізольованих індивідів: ${isolated} (увімкніть «Ізольовані», щоб показати)`);
  renderHeader(); renderClassFilter(); renderSide(); renderProps();
  requestAnimationFrame(() => { S.graph.cy.resize(); S.graph.render(S.ont, $('#layout').value); });
}

export function currentOntologyId() { return S.ont?.id; }

async function reload(keepSel = true) {
  const positions = {};
  S.graph.cy.nodes().forEach(n => { positions[n.id()] = { ...n.position() }; });
  S.ont = await api.get(S.ont.id);
  renderHeader(); renderClassFilter(); renderSide();
  S.graph.render(S.ont, null);
  // зберегти розташування існуючих вершин; нові — поруч із центром
  const cy = S.graph.cy; const ext = cy.extent();
  let newOnes = 0;
  cy.nodes().forEach(n => {
    if (positions[n.id()]) n.position(positions[n.id()]);
    else { newOnes++; n.position({ x: (ext.x1 + ext.x2) / 2 + (Math.random() - .5) * 120, y: (ext.y1 + ext.y2) / 2 + (Math.random() - .5) * 120 }); }
  });
  if (!Object.keys(positions).length || newOnes > 10) S.graph.layout($('#layout').value);
  if (keepSel && S.sel.kind && !exists(S.sel.kind, S.sel.id)) S.sel = { kind: null, id: null };
  renderProps();
  if (S.sel.kind) S.graph.select(S.sel.kind, S.sel.id);
}

function exists(kind, id) {
  return { individual: ind, class: cls, relation: rel, source: src }[kind]?.(id) !== undefined;
}

// ------------------------------------------------------------------ header
function renderHeader() {
  const o = S.ont;
  $('#ed-name').value = o.name;
  $('#ed-desc').value = o.description || '';
  $('#ed-test-badge').hidden = !o.is_test_data;
  const parts = [];
  if (o.query) parts.push(`Запит: «${o.query}»`);
  if (o.provider) parts.push(`Джерело даних: ${o.provider === 'demo' ? 'тестовий корпус' : o.provider}`);
  parts.push(`Створено: ${fmtDate(o.created_at)}`, `Змінено: ${fmtDate(o.updated_at)}`);
  $('#ed-meta').textContent = parts.join(' · ');
  $('#ed-meta').title = `IRI: ${o.iri}`;
  $('#cnt-ind').textContent = o.individuals.length;
  $('#cnt-cls').textContent = o.classes.length;
  $('#cnt-rel').textContent = o.relations.length;
  $('#cnt-src').textContent = o.sources.length;
}

function renderClassFilter() {
  const box = $('#class-filter'); box.replaceChildren(h('span', { class: 'muted small', text: 'Класи:' }));
  const items = S.ont.classes.map(c => ({ key: c.id, label: `${c.label} (${c.individual_count})`, color: c.color }));
  const unc = S.ont.individuals.filter(i => !i.class_ids.length).length;
  if (unc) items.push({ key: UNCLASSIFIED, label: `Некласифіковано (${unc})`, color: GRAY });
  for (const it of items) {
    const cb = h('input', { type: 'checkbox', checked: !S.graph.hiddenClasses.has(it.key) });
    cb.addEventListener('change', () => S.graph.setClassVisible(it.key, cb.checked));
    box.append(h('label', {}, cb, h('span', { class: 'dot', style: { background: it.color } }), it.label));
  }
}

// ------------------------------------------------------------------ side list
function renderSide() {
  $$('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === S.tab));
  $('#btn-add').disabled = S.tab === 'sources';
  const q = $('#side-filter').value.trim().toLowerCase();
  const list = $('#side-list'); list.replaceChildren();
  const match = (s) => !q || (s || '').toLowerCase().includes(q);
  const item = (kind, id, color, label, sub) => {
    const li = h('li', { class: S.sel.kind === kind && S.sel.id === id ? 'selected' : '', onclick: () => select(kind, id, true) },
      color ? h('span', { class: 'dot', style: { background: color } }) : null, h('span', { class: 'lbl', text: label, title: label }),
      sub ? h('span', { class: 'sub', text: sub }) : null);
    list.append(li);
  };
  if (S.tab === 'individuals') {
    for (const i of S.ont.individuals) {
      const cs = i.class_ids.map(cls).filter(Boolean);
      if (!match(i.label) && !i.aliases.some(match)) continue;
      item('individual', i.id, cs[0]?.color || GRAY, i.label, cs.map(c => c.label).join(', ') || 'Некласифіковано');
    }
  } else if (S.tab === 'classes') {
    for (const c of S.ont.classes) if (match(c.label) || match(c.name)) item('class', c.id, c.color, c.label, String(c.individual_count));
  } else if (S.tab === 'relations') {
    for (const r of S.ont.relations) {
      const t = relText(r); if (!match(t)) continue;
      item('relation', r.id, r.kind === 'associative' ? '#cbd5e1' : '#475569', t, r.kind === 'associative' ? 'асоц.' : '');
    }
  } else {
    for (const s of S.ont.sources) if (match(s.title) || match(s.url))
      item('source', s.id, s.status === 'ok' ? '#16a34a' : '#dc2626', s.title || s.url, s.status === 'ok' ? '' : 'помилка');
  }
  if (!list.children.length) list.append(h('li', { class: 'muted', text: q ? 'Нічого не знайдено' : 'Список порожній' }));
}

function select(kind, id, fromList) {
  S.sel = { kind, id };
  if (fromList) S.graph.select(kind, id);
  if (kind && kind !== 'source') {
    const tab = { individual: 'individuals', class: 'classes', relation: 'relations' }[kind];
    if (tab && tab !== S.tab && !fromList) { S.tab = tab; }
  }
  renderSide(); renderProps();
}

// ------------------------------------------------------------------ properties
function kv(rows) {
  const dl = h('dl', { class: 'kv' });
  for (const [k, v] of rows) { if (v === null || v === undefined || v === '') continue; dl.append(h('dt', { text: k }), h('dd', {}, v)); }
  return dl;
}

function renderProps() {
  const box = $('#props'); box.replaceChildren();
  const { kind, id } = S.sel;
  if (!kind) { box.append(h('div', { class: 'empty', text: 'Оберіть вершину або ребро на графі чи елемент у списку, щоб переглянути та редагувати властивості.' })); return; }
  if (kind === 'individual') return propsIndividual(box, ind(id));
  if (kind === 'class') return propsClass(box, cls(id));
  if (kind === 'relation') return propsRelation(box, rel(id));
  if (kind === 'source') return propsSource(box, src(id));
}

function confText(v, method) {
  if (v === null || v === undefined) return method === 'manual' ? 'встановлено вручну' : 'не визначено';
  return `${(v * 100).toFixed(0)}% (евристична оцінка)`;
}

function propsIndividual(box, i) {
  if (!i) return;
  const cs = i.class_ids.map(cls).filter(Boolean);
  box.append(h('div', { class: 'muted small', text: 'Індивід (owl:NamedIndividual)' }), h('h3', { text: i.label }),
    h('div', {}, cs.length ? cs.map(c => h('span', { class: 'tag', style: { background: c.color }, text: c.label })) : h('span', { class: 'tag gray', text: 'Некласифіковано' })));
  box.append(kv([
    ['IRI', h('code', { class: 'small', text: i.iri })],
    ['Альтернативні назви', i.aliases.join(', ')],
    ['Згадок у текстах', String(i.mention_count)],
    ['Впевненість класу', h('span', { text: confText(i.confidence, i.confidence_method), title: i.confidence_method || '' })],
    ['Походження', { auto: 'автоматично', manual: 'вручну', imported: 'імпорт' }[i.origin] || i.origin],
    ['Опис', i.description],
  ]));
  const out = S.ont.relations.filter(r => r.subject_id === i.id), inn = S.ont.relations.filter(r => r.object_id === i.id);
  box.append(h('b', { text: `Відношення (${out.length + inn.length})` }));
  const ul = h('ul', { class: 'rel-list' });
  for (const r of [...out, ...inn]) ul.append(h('li', { text: relText(r) + (r.kind === 'associative' ? ' (асоц.)' : ''), onclick: () => select('relation', r.id, true) }));
  if (!out.length && !inn.length) ul.append(h('li', { class: 'muted', text: 'Немає' }));
  box.append(ul);
  const srcs = i.source_ids.map(src).filter(Boolean);
  if (srcs.length) {
    box.append(h('b', { text: `Джерела (${srcs.length})` }));
    box.append(h('ul', { class: 'rel-list' }, srcs.map(s => h('li', {}, safeLink(s.url, s.title || s.url)))));
  }
  box.append(h('div', { class: 'btn-row' },
    h('button', { class: 'btn small primary', text: 'Редагувати', onclick: () => editIndividual(i) }),
    h('button', { class: 'btn small', text: '+ Відношення', onclick: () => addRelation(i.id) }),
    h('button', { class: 'btn small danger', text: 'Видалити', onclick: () => deleteIndividual(i) })));
}

function propsClass(box, c) {
  if (!c) return;
  const members = S.ont.individuals.filter(i => i.class_ids.includes(c.id));
  const parent = c.parent_id ? cls(c.parent_id) : null;
  box.append(h('div', { class: 'muted small', text: 'Клас (owl:Class)' }), h('h3', {}, h('span', { class: 'tag', style: { background: c.color }, text: ' ' }), c.label));
  box.append(kv([['Ім\'я', c.name], ['IRI', h('code', { class: 'small', text: c.iri })], ['Батьківський клас', parent ? parent.label : '—'],
    ['Опис', c.description], ['Походження', { auto: 'автоматично', manual: 'вручну', imported: 'імпорт' }[c.origin] || c.origin]]));
  box.append(h('b', { text: `Індивіди класу (${members.length})` }));
  box.append(h('ul', { class: 'rel-list' }, members.length ? members.map(m => h('li', { text: m.label, onclick: () => select('individual', m.id, true) })) : h('li', { class: 'muted', text: 'Немає' })));
  box.append(h('div', { class: 'btn-row' },
    h('button', { class: 'btn small primary', text: 'Редагувати', onclick: () => editClass(c) }),
    h('button', { class: 'btn small danger', text: 'Видалити', onclick: () => deleteClass(c, members.length) })));
}

function propsRelation(box, r) {
  if (!r) return;
  const s = ind(r.subject_id), o = ind(r.object_id), source = r.source_id ? src(r.source_id) : null;
  box.append(h('div', { class: 'muted small', text: r.kind === 'associative' ? 'Асоціативний зв\'язок' : 'Семантичне відношення (owl:ObjectProperty)' }),
    h('h3', { text: r.predicate }));
  if (r.kind === 'associative') box.append(h('div', { class: 'notice warn small', text: 'Сутності неодноразово згадуються разом в одному реченні. Це НЕ підтверджене семантичне відношення — за потреби змініть тип відношення.' }));
  box.append(kv([
    ['Суб\'єкт', h('a', { href: '#', text: s?.label, onclick: (e) => { e.preventDefault(); select('individual', s.id, true); } })],
    ['Відношення', `${r.predicate} (${r.label})`],
    ['Об\'єкт', h('a', { href: '#', text: o?.label, onclick: (e) => { e.preventDefault(); select('individual', o.id, true); } })],
    ['Метод', r.method],
    ['Впевненість', r.confidence === null || r.confidence === undefined ? (r.kind === 'associative' ? "не оцінюється (асоціативний зв'язок)" : 'не визначено')
      : h('span', { text: `${(r.confidence * 100).toFixed(0)}%`, title: 'Евристична оцінка: апріорна точність методу виявлення, комбінована для кількох незалежних підтверджень. Не є каліброваною ймовірністю.' })],
    ['Підтверджень', String(r.support_count)],
    ['Джерело', source ? safeLink(source.url, source.title || source.url) : null],
  ]));
  if (r.evidence) box.append(h('b', { text: 'Речення-підстава' }), h('div', { class: 'evidence', text: r.evidence }));
  box.append(h('div', { class: 'btn-row' },
    h('button', { class: 'btn small primary', text: 'Редагувати', onclick: () => editRelation(r) }),
    h('button', { class: 'btn small danger', text: 'Видалити', onclick: () => deleteRelation(r) })));
}

function propsSource(box, s) {
  if (!s) return;
  box.append(h('div', { class: 'muted small', text: 'Джерело інформації' }), h('h3', { text: s.title || s.url }));
  if (s.is_test_data) box.append(h('div', { class: 'notice warn small', text: 'Тестовий документ із локального корпусу (не результат веб-пошуку).' }));
  const used = S.ont.individuals.filter(i => i.source_ids.includes(s.id)).length;
  box.append(kv([['URL', safeLink(s.url)], ['Пошуковий сервіс', s.provider], ['Мова', s.language],
    ['Стан', s.status === 'ok' ? 'оброблено' : s.status === 'skipped' ? 'пропущено' : 'помилка'], ['Причина', s.error],
    ['Отримано', fmtDate(s.retrieved_at)], ['Індивідів із джерела', String(used)], ['Фрагмент', s.snippet]]));
}

// ------------------------------------------------------------------ editing
const classOptions = () => S.ont.classes.map(c => ({ value: c.id, label: c.label }));
const indOptions = () => S.ont.individuals.map(i => ({ value: i.id, label: i.label }));
const predDatalist = () => S.vocab.relations.map(r => ({ value: r.name, label: `${r.label} — ${r.description}` }));
const splitAliases = (s) => (s || '').split(',').map(x => x.trim()).filter(Boolean);

async function run(fn, okMsg) {
  try { await fn(); if (okMsg) toast(okMsg, 'ok'); await reload(); }
  catch (e) { handleError(e); }
}

function addElement() {
  if (S.tab === 'individuals') return addIndividual();
  if (S.tab === 'classes') return addClass();
  if (S.tab === 'relations') return addRelation();
}

async function addIndividual() {
  const v = await modalForm('Новий індивід', [
    { name: 'label', label: 'Назва', required: true },
    { name: 'class_ids', label: 'Класи', type: 'checks', options: classOptions(), value: [] },
    { name: 'aliases', label: 'Альтернативні назви (через кому)' },
    { name: 'description', label: 'Опис', type: 'textarea' }]);
  if (!v) return;
  await run(async () => {
    const r = await api.el(S.ont.id, 'individuals').create({ label: v.label, class_ids: v.class_ids, aliases: splitAliases(v.aliases), description: v.description });
    S.sel = { kind: 'individual', id: r.id };
  }, 'Індивід додано');
}

async function editIndividual(i) {
  const v = await modalForm('Редагування індивіда', [
    { name: 'label', label: 'Назва', required: true, value: i.label },
    { name: 'class_ids', label: 'Класи (ручне виправлення класифікації)', type: 'checks', options: classOptions(), value: i.class_ids },
    { name: 'aliases', label: 'Альтернативні назви (через кому)', value: i.aliases.join(', ') },
    { name: 'description', label: 'Опис', type: 'textarea', value: i.description }]);
  if (!v) return;
  const body = { label: v.label, aliases: splitAliases(v.aliases), description: v.description };
  const changed = v.class_ids.slice().sort().join() !== i.class_ids.slice().sort().join();
  if (changed) body.class_ids = v.class_ids;
  await run(() => api.el(S.ont.id, 'individuals').update(i.id, body), 'Зміни збережено');
}

async function deleteIndividual(i) {
  const n = S.ont.relations.filter(r => r.subject_id === i.id || r.object_id === i.id).length;
  if (!await confirmDialog('Видалити індивід?', `Індивід «${i.label}» буде видалено разом із пов'язаними відношеннями (${n}).`)) return;
  await run(async () => { await api.el(S.ont.id, 'individuals').remove(i.id); S.sel = { kind: null, id: null }; }, 'Індивід видалено');
}

async function addClass() {
  const v = await modalForm('Новий клас', [
    { name: 'label', label: 'Назва класу', required: true },
    { name: 'name', label: 'Ім\'я в IRI (необов\'язково)', placeholder: 'Наприклад: ResearchLab', hint: 'Якщо не задано — формується з назви (CamelCase, латиниця)' },
    { name: 'parent_id', label: 'Батьківський клас', type: 'select', options: [{ value: '', label: '— немає —' }, ...classOptions()] },
    { name: 'description', label: 'Опис', type: 'textarea' }]);
  if (!v) return;
  await run(async () => {
    const r = await api.el(S.ont.id, 'classes').create({ label: v.label, name: v.name || null, parent_id: v.parent_id || null, description: v.description });
    S.sel = { kind: 'class', id: r.id };
  }, 'Клас додано');
}

async function editClass(c) {
  const v = await modalForm('Редагування класу', [
    { name: 'label', label: 'Назва класу', required: true, value: c.label },
    { name: 'parent_id', label: 'Батьківський клас', type: 'select', value: c.parent_id || '',
      options: [{ value: '', label: '— немає —' }, ...classOptions().filter(o => o.value !== c.id)] },
    { name: 'description', label: 'Опис', type: 'textarea', value: c.description }]);
  if (!v) return;
  await run(() => api.el(S.ont.id, 'classes').update(c.id, { label: v.label, description: v.description, parent_id: v.parent_id || null }), 'Зміни збережено');
}

async function deleteClass(c, members) {
  if (!await confirmDialog('Видалити клас?', `Клас «${c.label}» буде видалено. ${members} індивід(ів) втратять належність до нього (самі індивіди залишаться).`)) return;
  await run(async () => { await api.el(S.ont.id, 'classes').remove(c.id); S.sel = { kind: null, id: null }; }, 'Клас видалено');
}

async function addRelation(subjectId = '') {
  if (S.ont.individuals.length < 2) return toast('Для відношення потрібно щонайменше два індивіди', 'warn');
  const v = await modalForm('Нове відношення', [
    { name: 'subject_id', label: 'Суб\'єкт (початковий індивід)', type: 'select', options: indOptions(), value: subjectId },
    { name: 'predicate', label: 'Тип відношення', required: true, list: 'pred-list', datalist: predDatalist(), value: 'relatedTo',
      hint: 'Оберіть зі списку або введіть власний ідентифікатор у стилі lowerCamelCase' },
    { name: 'object_id', label: 'Об\'єкт (кінцевий індивід)', type: 'select', options: indOptions() },
    { name: 'evidence', label: 'Обґрунтування / підстава', type: 'textarea' }]);
  if (!v) return;
  await run(async () => {
    const r = await api.el(S.ont.id, 'relations').create(v);
    S.sel = { kind: 'relation', id: r.id };
  }, 'Відношення додано');
}

async function editRelation(r) {
  const v = await modalForm('Редагування відношення', [
    { name: 'subject_id', label: 'Суб\'єкт', type: 'select', options: indOptions(), value: r.subject_id },
    { name: 'predicate', label: 'Тип відношення', required: true, list: 'pred-list', datalist: predDatalist(), value: r.predicate },
    { name: 'object_id', label: 'Об\'єкт', type: 'select', options: indOptions(), value: r.object_id }]);
  if (!v) return;
  await run(() => api.el(S.ont.id, 'relations').update(r.id, v), 'Зміни збережено');
}

async function deleteRelation(r) {
  if (!await confirmDialog('Видалити відношення?', relText(r))) return;
  await run(async () => { await api.el(S.ont.id, 'relations').remove(r.id); S.sel = { kind: null, id: null }; }, 'Відношення видалено');
}

// ------------------------------------------------------------------ ontology-level actions
async function saveMeta() {
  const name = $('#ed-name').value.trim();
  if (!name) { toast('Назва онтології не може бути порожньою', 'err'); $('#ed-name').value = S.ont.name; return; }
  try {
    await api.update(S.ont.id, { name, description: $('#ed-desc').value.trim() });  // AUD-012
    S.ont = await api.get(S.ont.id); renderHeader();
    $('#ed-saved').textContent = `Збережено ${new Date().toLocaleTimeString('uk-UA')}`;
    toast('Онтологію збережено', 'ok');
  } catch (e) { handleError(e); }
}

async function saveCopy() {
  const v = await modalForm('Зберегти копію онтології', [{ name: 'name', label: 'Назва копії', required: true, value: `${S.ont.name} (копія)` }], 'Створити копію');
  if (!v) return;
  try { const r = await api.copy(S.ont.id, { name: v.name }); toast('Копію створено', 'ok'); location.hash = `#/editor/${r.id}`; }
  catch (e) { handleError(e); }
}

async function validate() {
  try {
    const r = await api.validate(S.ont.id);
    const body = [h('p', { class: r.ok ? 'notice ok' : 'notice err', text: r.ok ? 'Структура онтології коректна: посилання цілісні, ідентифікатори унікальні.' : `Знайдено помилок: ${r.errors.length}` })];
    const titles = { structural: 'Структурні перевірки', logical: 'Логічні перевірки (domain/range, неперетинні класи, цикли)', factual: 'Простежуваність (докази, джерела, впевненість)' };
    const issues = r.issues || [];
    for (const level of ['structural', 'logical', 'factual']) {
      const items = issues.filter(i => i.level === level);
      body.push(h('b', { class: 'issues-level', text: `${titles[level]}: ${items.length ? items.length + ' зауваж.' : 'без зауважень'}` }));
      if (items.length) body.push(h('ul', { class: 'small' }, items.slice(0, 30).map(i => h('li', { text: (i.severity === 'error' ? 'Помилка: ' : '') + i.message }))));
      if (items.length > 30) body.push(h('div', { class: 'muted small', text: `… і ще ${items.length - 30}` }));
    }
    $('#modal-title').textContent = 'Перевірка цілісності';
    $('#modal-body').replaceChildren(...body);
    $('#modal-actions').replaceChildren(h('button', { class: 'btn primary', text: 'Закрити', onclick: () => { $('#modal').hidden = true; } }));
    $('#modal').hidden = false;
  } catch (e) { handleError(e); }
}

async function exportAs(fmt) {
  $('#export-menu').hidden = true;
  try {
    const resp = await fetch(api.exportUrl(S.ont.id, fmt));
    if (!resp.ok) {
      let msg = `Помилка експорту (HTTP ${resp.status})`;
      try { const j = await resp.json(); msg = j.error?.message || msg; if (j.error?.details?.errors) msg += ': ' + j.error.details.errors.slice(0, 3).join('; '); } catch (_) { /* не JSON */ }
      throw new Error(msg);
    }
    const blob = await resp.blob();
    const name = (resp.headers.get('Content-Disposition') || '').match(/filename="([^"]+)"/)?.[1] || `ontology.${fmt}`;
    const a = h('a', { href: URL.createObjectURL(blob), download: name });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    toast(`Експортовано: ${name}`, 'ok');
  } catch (e) { handleError(e); }
}
