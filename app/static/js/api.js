// HTTP/JSON-клієнт REST API
export class ApiError extends Error {
  constructor(status, code, message, details) {
    super(message); this.status = status; this.code = code; this.details = details || {};
  }
}

async function request(method, url, body, isForm = false) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    if (isForm) opts.body = body;
    else { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
  }
  let resp;
  try { resp = await fetch(url, opts); }
  catch (e) { throw new ApiError(0, 'network', 'Сервер недоступний. Перевірте, чи запущено застосунок.'); }
  if (resp.status === 204) return null;
  const ct = resp.headers.get('Content-Type') || '';
  const data = ct.includes('application/json') ? await resp.json() : await resp.text();
  if (!resp.ok) {
    const err = (data && data.error) || {};
    let msg = err.message || `Помилка HTTP ${resp.status}`;
    if (err.details && err.details.fields) msg += ': ' + err.details.fields.map(f => `${f.field} — ${f.message}`).join('; ');
    if (err.details && err.details.errors) msg += ': ' + err.details.errors.slice(0, 5).join('; ');
    throw new ApiError(resp.status, err.code || 'http_error', msg, err.details);
  }
  return data;
}

const enc = encodeURIComponent;

export const api = {
  health: () => request('GET', '/api/health'),
  providers: () => request('GET', '/api/providers'),
  vocabulary: () => request('GET', '/api/vocabulary'),
  search: (body) => request('POST', '/api/search', body),
  startAnalysis: (body) => request('POST', '/api/analysis', body),
  job: (id) => request('GET', `/api/analysis/${enc(id)}`),
  cancelJob: (id) => request('POST', `/api/analysis/${enc(id)}/cancel`),
  list: () => request('GET', '/api/ontologies'),
  create: (body) => request('POST', '/api/ontologies', body),
  get: (id) => request('GET', `/api/ontologies/${enc(id)}`),
  update: (id, body) => request('PATCH', `/api/ontologies/${enc(id)}`, body),
  remove: (id) => request('DELETE', `/api/ontologies/${enc(id)}`),
  copy: (id, body) => request('POST', `/api/ontologies/${enc(id)}/copy`, body),
  validate: (id) => request('GET', `/api/ontologies/${enc(id)}/validate`),
  importFile: (file) => { const fd = new FormData(); fd.append('file', file); return request('POST', '/api/ontologies/import', fd, true); },
  exportUrl: (id, fmt) => `/api/ontologies/${enc(id)}/export?format=${enc(fmt)}`,
  el: (id, kind) => ({
    create: (body) => request('POST', `/api/ontologies/${enc(id)}/${kind}`, body),
    update: (eid, body) => request('PATCH', `/api/ontologies/${enc(id)}/${kind}/${enc(eid)}`, body),
    remove: (eid) => request('DELETE', `/api/ontologies/${enc(id)}/${kind}/${enc(eid)}`),
  }),
};
