// Допоміжні функції інтерфейсу. Увесь динамічний текст вставляється через textContent (захист від XSS).
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

/** Безпечне посилання: лише http/https, нова вкладка без передачі referrer. */
export function safeLink(url, text) {
  try {
    const u = new URL(url);
    if (u.protocol === 'http:' || u.protocol === 'https:') {
      return h('a', { href: u.href, target: '_blank', rel: 'noopener noreferrer nofollow', text: text || url });
    }
  } catch (_) { /* некоректний URL */ }
  return h('span', { text: text || url, title: 'Посилання недоступне (тестове або некоректне джерело)' });
}

export function toast(message, kind = '') {
  const t = h('div', { class: `toast ${kind}`, text: message });
  $('#toasts').append(t);
  setTimeout(() => t.remove(), kind === 'err' ? 8000 : 4000);
}

export function fmtDate(s) {
  if (!s) return '';
  const d = new Date(s);
  return isNaN(d) ? s : d.toLocaleString('uk-UA', { dateStyle: 'short', timeStyle: 'short' });
}

// BUG-011: поточне відкрите модальне вікно; закривається як «Скасувати» при будь-якій навігації
let activeClose = null;

/** Закриває відкрите модальне вікно без виконання дії (викликається маршрутизатором). */
export function closeModal() {
  if (activeClose) activeClose();
  $('#modal').hidden = true;
}

/** Модальна форма. fields: [{name,label,type,value,options,required}] → Promise<values|null> */
export function modalForm(title, fields, okText = 'Зберегти') {
  closeModal();
  return new Promise((resolve) => {
    const modal = $('#modal');
    $('#modal-title').textContent = title;
    const body = $('#modal-body'); body.replaceChildren();
    const inputs = {};
    for (const f of fields) {
      let input;
      if (f.type === 'select') {
        input = h('select', { name: f.name }, (f.options || []).map(o => h('option', { value: o.value, text: o.label, selected: o.value === f.value })));
      } else if (f.type === 'checks') {
        input = h('div', { class: 'checks' }, (f.options || []).map(o => h('label', { class: 'check' },
          h('input', { type: 'checkbox', value: o.value, checked: (f.value || []).includes(o.value) }), o.label)));
        if (!(f.options || []).length) input.append(h('span', { class: 'muted', text: 'Немає елементів' }));
      } else if (f.type === 'textarea') {
        input = h('textarea', { name: f.name, maxlength: f.max || 2000 }); input.value = f.value || '';
      } else {
        input = h('input', { name: f.name, type: f.type || 'text', maxlength: f.max || 300, list: f.list || null, placeholder: f.placeholder || '' });
        input.value = f.value || '';
      }
      inputs[f.name] = input;
      body.append(h('label', { class: 'field' }, h('span', {}, f.label, f.required ? h('b', { class: 'req', text: ' *' }) : null), input,
        f.hint ? h('small', { class: 'muted', text: f.hint }) : null));
      if (f.datalist) body.append(h('datalist', { id: f.list }, f.datalist.map(o => h('option', { value: o.value, text: o.label }))));
    }
    const err = h('div', { class: 'notice err', hidden: true }); body.append(err);
    const close = (val) => { activeClose = null; modal.hidden = true; document.removeEventListener('keydown', onKey); resolve(val); };
    activeClose = () => close(null);
    const submit = () => {
      const values = {};
      for (const f of fields) {
        const el = inputs[f.name];
        values[f.name] = f.type === 'checks' ? $$('input:checked', el).map(i => i.value) : el.value.trim();
        if (f.required && !values[f.name]) { err.textContent = `Заповніть поле «${f.label}»`; err.hidden = false; el.focus(); return; }
      }
      close(values);
    };
    const onKey = (e) => {
      if (e.key === 'Escape') close(null);
      if (e.key === 'Enter' && e.target.tagName === 'INPUT') { e.preventDefault(); submit(); }
    };
    document.addEventListener('keydown', onKey);
    $('#modal-actions').replaceChildren(
      h('button', { class: 'btn', text: 'Скасувати', onclick: () => close(null) }),
      h('button', { class: 'btn primary', text: okText, onclick: submit }));
    modal.hidden = false;
    const first = Object.values(inputs)[0];
    if (first && first.focus) setTimeout(() => first.focus(), 30);
  });
}

export function confirmDialog(title, message, okText = 'Видалити') {
  closeModal();
  return new Promise((resolve) => {
    const modal = $('#modal');
    $('#modal-title').textContent = title;
    $('#modal-body').replaceChildren(h('p', { text: message }));
    const close = (v) => { activeClose = null; modal.hidden = true; resolve(v); };
    activeClose = () => close(false);
    $('#modal-actions').replaceChildren(
      h('button', { class: 'btn', text: 'Скасувати', onclick: () => close(false) }),
      h('button', { class: 'btn primary', text: okText, onclick: () => close(true) }));
    modal.hidden = false;
  });
}
