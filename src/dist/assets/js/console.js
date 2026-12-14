const TASKS_URL = '/tasks';
const CHAT_URL = '/chat';
const CANCEL_URL = '/cancel';
const PAUSE_URL = '/pause';
const RESUME_URL = '/resume';
const SANDBOX_URL = `http://${location.hostname || '127.0.0.1'}:8080/`;
const ACTIONS_STREAM_URL = '/tasks/stream/actions';
const TOKENS_STREAM_URL = '/tasks/stream/tokens';
const POLL_INTERVAL = 2000;
const HOLD_MS = 350, MOVE_SLOP = 8;
const LABEL_MAX_CHARS = 22, LABEL_CHAR_W = 6.6, LABEL_LINE_H = 13, LABEL_GAP = 16;
const TOKEN_BUFFER_MAX = 1200, TOKEN_BUFFER_TRIM = 700;
const WORLD_PREVIEW_CHARS = 700;
const CHAT_ROLES = ['agent', 'world', 'user', 'situation'];

const $ = id => document.getElementById(id);

const state = {
  tasks: new Map(),
  outputSeen: new Map(),
  outputRendered: new Map(),
  outputTimer: null,
  selected: null,
  selectionOrigin: null,
  root: null,
  paused: false,
  error: null,
  engineError: null,
  metrics: { actions: 0, apm: 0 },
  stream: { connection: 'idle', task: null, action: null, lastChunkAt: null, lastPingAt: null, retryTimer: null, tokenTask: null },
  tokens: { buffer: '' },
  chat: [],
  chatView: { follow: true, expanded: new Set(), prev: [], savedScroll: 0 },
  chatDraft: { text: '', pending: false, delivered: false, error: null, timer: null },
  chatBaseline: false,
  chatSeenSituation: null,
  chatRefreshTimer: null,
  paneFocus: 'topology',
  engineWasActive: false,
  paneResizing: false,
  paneTransitionTimer: null,
  form: { open: false, x: 0, y: 0, title: '', imports: [], error: null, pending: false, tipDraft: '', runError: null },
  link: { open: false, taskId: null, query: '', items: [], index: -1, error: null, pending: false },
  deleteConfirm: { open: false, taskId: null, pending: false, error: null },
  mutation: { kind: null },
  gesture: { mode: 'idle', pointerId: null, sourceId: null, targetId: null, edge: null, startX: 0, startY: 0, x: 0, y: 0, holdTimer: null, armed: false, suppressClickUntil: 0, targetValid: false },
  toast: { timer: null },
  stop: { confirming: false, pending: false, error: null },
  pause: { pending: false },
  mode: 'flow',
  notifications: { items: [], seq: 0 },
  envelopeSeen: false,
  find: { open: false, query: '', rootMatches: [], index: 0, returnState: null },
  layout: { nodes: new Map(), edges: [], bounds: null, sig: null },
  viewport: d3.zoomIdentity,
  fitPending: true,
  editorPointer: null,
  mapFull: false,
  renderScheduled: false,
  pendingCreateSelect: null,
};

/* ---------- utils ---------- */

function el(tag, props = {}, children = []) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k === 'dataset') Object.assign(n.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') n.addEventListener(k.slice(2).toLowerCase(), v);
    else n.setAttribute(k, v);
  }
  for (const c of (Array.isArray(children) ? children : [children])) {
    if (c == null) continue;
    n.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return n;
}
function svgEl(tag, attrs = {}) {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
  return n;
}
function clamp(n, lo, hi) { return Math.max(lo, Math.min(hi, n)); }
function reducedMotion() { return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches; }
function normKind(k) { return k === 'root' || k === 'branch' || k === 'leaf' ? k : 'leaf'; }
function normStatus(s) {
  if (s === 'awake' || s === 'sleeping' || s === 'failing' || s === 'learning') return s;
  return 'sleeping';
}
function normError(raw) { if (raw == null) return null; const text = String(raw).trim(); return text || null; }
function normMetric(v) { return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : 0; }
function normMetrics(raw) {
  const m = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {};
  return { actions: normMetric(m.actions), apm: normMetric(m.apm) };
}
function normImports(raw) { return Array.isArray(raw) ? [...new Set(raw.map(String))] : []; }
function tsToMs(ts) {
  if (ts == null || ts === '') return null;
  if (typeof ts === 'number') return ts > 1e12 ? ts : ts * 1000;
  const num = Number(ts);
  if (Number.isFinite(num) && ts !== '') return num > 1e12 ? num : num * 1000;
  const parsed = Date.parse(String(ts));
  return Number.isFinite(parsed) ? parsed : null;
}
function relativeTime(ts) {
  const ms = tsToMs(ts);
  if (ms == null) return '—';
  const diff = Math.max(0, Date.now() - ms) / 1000;
  if (diff < 10) return 'now';
  if (diff < 60) return `${Math.floor(diff)}s`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h`;
  return `${Math.floor(diff / 86400)}d`;
}
function timeLabel(ts) {
  if (ts == null) return '';
  const ms = tsToMs(ts);
  if (ms == null) return String(ts);
  const d = new Date(ms);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}
function hashStr(s) {
  let h = 5381;
  for (let i = 0; i < s.length; i++) h = ((h << 5) + h) ^ s.charCodeAt(i);
  return (h >>> 0).toString(36);
}
function isRoot(t) { return t && t.kind === 'root'; }
function getRoots() { return [...state.tasks.values()].filter(isRoot); }
function awakeCount() { let n = 0; for (const t of state.tasks.values()) if (t.status === 'awake') n++; return n; }
function learningCount() { let n = 0; for (const t of state.tasks.values()) if (t.status === 'learning') n++; return n; }
function currentLearningTask() { for (const t of state.tasks.values()) if (t.status === 'learning') return t; return null; }
function liveTaskId() {
  if (state.stream.task && state.tasks.has(state.stream.task)) return state.stream.task;
  for (const t of state.tasks.values()) if (t.status === 'awake') return t.id;
  const learner = currentLearningTask();
  if (learner) return learner.id;
  return null;
}
function pendingSituation() {
  const msg = state.chat[state.chat.length - 1];
  return msg && msg.role === 'situation' ? msg : null;
}
function situationPayload(msg) {
  if (!msg || msg.role !== 'situation') return null;
  return msg.content && typeof msg.content === 'object' && !Array.isArray(msg.content) ? msg.content : null;
}
function situationAnchorId() {
  const p = situationPayload(pendingSituation());
  if (!p) return null;
  return p.root != null ? String(p.root) : (p.task != null ? String(p.task) : null);
}
function isApprovalSituation(msg) {
  const p = situationPayload(msg);
  return !!p && p.type === 'tool-approval';
}
function isReviewSituation(msg) {
  const p = situationPayload(msg);
  return !!p && p.type === 'review';
}
function workActive() { return awakeCount() > 0 || learningCount() > 0 || !!pendingSituation(); }
function topologyLocked() { return workActive(); }
function mutationInFlight() { return !!state.mutation.kind; }

function scheduleRender() {
  if (state.renderScheduled) return;
  state.renderScheduled = true;
  requestAnimationFrame(() => { state.renderScheduled = false; render(); });
}
function showToast(text, isError = false, ms = 0) {
  const box = $('map-toast');
  if (!box) return;
  box.textContent = text;
  box.className = isError ? 'error' : '';
  clearTimeout(state.toast.timer);
  state.toast.timer = setTimeout(() => { box.className = 'hidden'; }, ms || (isError ? 5000 : 2600));
}

/* ---------- normalization ---------- */

function normTask(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const id = raw.title || raw.id || raw.name;
  if (!id) return null;
  const title = String(id);
  const output = raw.output == null ? '' : String(raw.output);
  return {
    id: title,
    title,
    task: raw.task != null ? String(raw.task) : '',
    kind: normKind(raw.kind),
    status: normStatus(raw.status != null ? raw.status : raw.state),
    timestamp: raw.timestamp !== undefined ? raw.timestamp : null,
    output,
    hasOutput: raw.has_output === true || output.length > 0,
    imports: normImports(raw.imports),
  };
}
function normRole(raw) { return CHAT_ROLES.includes(raw) ? raw : 'agent'; }
function parseSituationContent(raw) {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) return raw;
  if (typeof raw === 'string') {
    const text = raw.trim();
    if (text.startsWith('{')) {
      try {
        const parsed = JSON.parse(text);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
      } catch (e) { /* fall through */ }
    }
    return { type: 'unknown', raw };
  }
  return { type: 'unknown', raw: raw == null ? '' : raw };
}
function normChatMessage(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const role = normRole(raw.role);
  const content = role === 'situation'
    ? parseSituationContent(raw.content)
    : (raw.content == null ? '' : String(raw.content));
  return { timestamp: raw.timestamp !== undefined ? raw.timestamp : null, role, content };
}
function chatText(msg) {
  if (!msg) return '';
  return msg.role === 'situation' ? JSON.stringify(msg.content) : String(msg.content || '');
}
function chatKey(msg, index) {
  return `${index}|${msg.timestamp == null ? '' : msg.timestamp}|${msg.role}|${hashStr(chatText(msg))}`;
}

/* ---------- api ---------- */

async function apiError(res) {
  let detail = '';
  try {
    const body = await res.json();
    if (body && body.detail != null) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
  } catch (e) { /* ignore */ }
  const err = new Error(detail || `request failed (${res.status})`);
  err.status = res.status;
  return err;
}
async function api(url, method, body) {
  const opts = { method, headers: { accept: 'application/json' } };
  if (body !== undefined) {
    opts.headers['content-type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(url, opts);
  if (!res.ok) throw await apiError(res);
  try { return await res.json(); } catch (e) { return {}; }
}
function createRoot(title, imports) { return api(TASKS_URL, 'POST', { task: title, imports, dependencies: imports }); }
function putImports(title, imports) { return api(TASKS_URL, 'PUT', { task: title, imports, dependencies: imports }); }
function putTip(title, tip, imports) { return api(TASKS_URL, 'PUT', { task: title, tip, imports, dependencies: imports }); }
function deleteRoot(title) { return api(`${TASKS_URL}/${encodeURIComponent(title)}`, 'DELETE'); }
function runRoot(title) { return api(`${TASKS_URL}/${encodeURIComponent(title)}/run`, 'POST'); }
function postChat(message, order) {
  const body = order ? { message, order } : { message };
  return api(CHAT_URL, 'POST', body);
}
function humanError(e) {
  const m = String((e && e.message) || e || '');
  if (/failed to fetch|networkerror|load failed/i.test(m)) return 'backend unreachable';
  return m;
}

/* ---------- notifications ---------- */

function collectRootEvents(prev, next, seen) {
  if (!seen) return [];
  const changes = new Map();
  const add = (id, kind) => {
    const c = changes.get(id) || { new: false, started: false, failed: false, completed: false };
    c[kind] = true;
    changes.set(id, c);
  };
  for (const [id, t] of next) {
    if (!isRoot(t)) continue;
    const p = prev.get(id);
    if (!p) { add(id, 'new'); continue; }
    if (p.status !== t.status) {
      if (t.status === 'awake') add(id, 'started');
      if (t.status === 'failing') add(id, 'failed');
      if ((p.status === 'awake' || p.status === 'learning') && t.status === 'sleeping') add(id, 'completed');
    }
  }
  const out = [];
  for (const [id, c] of changes) {
    let text = null;
    if (c.failed) text = `Failed: ${id}`;
    else if (c.started) text = `Started: ${id}`;
    else if (c.completed) text = `Completed: ${id}`;
    else if (c.new) text = `New root: ${id}`;
    if (text) out.push({ text, taskId: id });
  }
  return out;
}
function notifyTaskEvents(events) { for (const e of events) pushNotification(e.text, e.taskId); }
function notifySituation(msg) {
  const p = situationPayload(msg) || {};
  if (!['question', 'tool-approval', 'review'].includes(p.type)) return;
  const root = p.root != null ? String(p.root) : (p.task != null ? String(p.task) : null);
  const kind = p.type === 'question' ? 'Question' : p.type === 'tool-approval' ? 'Action' : 'Review';
  pushNotification(`${kind}: ${root || 'waiting for you'}`, root, { situation: true });
}
function pushNotification(text, taskId = null, opts = {}) {
  const item = { id: ++state.notifications.seq, text, taskId, situation: !!opts.situation, at: Date.now() };
  state.notifications.items.unshift(item);
  while (state.notifications.items.length > 12) state.notifications.items.pop();
  renderNotifications();
  setTimeout(() => dismissNotification(item.id), 6000);
}
function dismissNotification(id) {
  state.notifications.items = state.notifications.items.filter(i => i.id !== id);
  renderNotifications();
}
function renderNotifications() {
  const stack = $('toast-stack');
  if (!stack) return;
  stack.replaceChildren();
  const items = state.notifications.items.slice(0, 3);
  for (const item of items) {
    const b = el('button', {
      class: 'event-toast', type: 'button', text: item.text,
      onclick: () => {
        dismissNotification(item.id);
        if (item.situation) { focusPane('chat', { force: true }); revealChatEnd(); }
        if (item.taskId && state.tasks.has(item.taskId)) selectRoot(item.taskId, 'notification');
      },
    });
    b.title = item.situation ? 'Show the situation' : (item.taskId ? `Open ${item.taskId}` : item.text);
    stack.append(b);
  }
  const hidden = state.notifications.items.length - items.length;
  if (hidden > 0) stack.append(el('div', { class: 'event-toast event-toast-more', text: `+${hidden} more` }));
  $('notification-live').textContent = items.map(i => i.text).join('. ');
}

/* ---------- chat adoption ---------- */

let chatPollAbort = null;
function sameChatPrefix(a, b) {
  if (a.length > b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (chatKey(a[i], i) !== chatKey(b[i], i)) return false;
  }
  return true;
}
function applyChat(rawMessages) {
  const messages = rawMessages.map(normChatMessage).filter(Boolean);
  if (!sameChatPrefix(state.chat, messages)) {
    state.chatView.expanded = new Set();
    state.chatView.prev = [];
  }
  state.chat = messages;
  const tail = messages[messages.length - 1];
  const key = tail && tail.role === 'situation' ? chatKey(tail, messages.length - 1) : null;
  if (!state.chatBaseline) {
    state.chatBaseline = true;
    state.chatSeenSituation = key;
    if (key) {
      state.chatView.follow = true;
      focusPane('chat', { force: true });
    }
  } else if (key && key !== state.chatSeenSituation) {
    notifySituation(tail);
    state.chatView.follow = true;
    focusPane('chat', { force: true });
  }
  state.chatSeenSituation = key;
  if (!messages.length) {
    const d = state.chatDraft;
    d.text = '';
    d.delivered = false;
    d.error = null;
    clearTimeout(d.timer);
    state.chatView.prev = [];
    state.chatView.expanded = new Set();
    state.chatView.follow = true;
    state.chatView.savedScroll = 0;
    const chip = $('chat-latest');
    if (chip) chip.classList.add('hidden');
  }
  scheduleRender();
}
async function fetchChat() {
  if (document.hidden) return;
  if (chatPollAbort) chatPollAbort.abort();
  const controller = new AbortController();
  chatPollAbort = controller;
  try {
    const res = await fetch(CHAT_URL, { signal: controller.signal, headers: { accept: 'application/json' } });
    if (res.status === 404) { applyChat([]); return; }
    if (!res.ok) throw await apiError(res);
    const data = await res.json();
    applyChat(Array.isArray(data.messages) ? data.messages : []);
  } catch (e) {
    if (e && e.name === 'AbortError') return;
    /* retain the last transcript; connectivity is surfaced by the task poll */
  } finally {
    if (chatPollAbort === controller) chatPollAbort = null;
  }
}
function revealChatEnd() {
  state.chatView.follow = true;
  const body = $('chat-body');
  if (body) body.scrollTop = body.scrollHeight;
  const chip = $('chat-latest');
  if (chip) chip.classList.add('hidden');
}

function applyEnvelope(env) {
  const first = !state.envelopeSeen;
  const prev = state.tasks;
  const arr = Array.isArray(env.tasks) ? env.tasks : [];
  const next = new Map();
  for (const raw of arr) {
    const t = normTask(raw);
    if (t) next.set(t.id, t);
  }
  state.tasks = next;
  for (const id of [...state.outputSeen.keys()]) if (!next.has(id)) state.outputSeen.delete(id);
  for (const id of [...state.outputRendered.keys()]) if (!next.has(id)) state.outputRendered.delete(id);
  state.metrics = normMetrics(env.metrics);
  state.paused = env.paused === true;
  state.engineError = normError(env.error);
  state.error = null;
  state.root = env.root != null ? String(env.root) : null;

  if (state.selected && !next.has(state.selected)) closeWorkspace();

  const events = collectRootEvents(prev, next, state.envelopeSeen);
  if (events.length) notifyTaskEvents(events);
  state.envelopeSeen = true;

  const active = workActive();
  if (first) focusPane(active ? 'chat' : 'topology', { force: true });
  else if (active !== state.engineWasActive) focusPane('chat', { force: true });
  if (active) {
    state.form.tipDraft = '';
    state.form.runError = null;
    const tipInput = $('ws-run-input');
    if (tipInput) tipInput.value = '';
  }
  if (!active && state.engineWasActive) {
    state.chatDraft.text = '';
    state.chatDraft.error = null;
    state.chatDraft.delivered = false;
    fetchChat();
  }
  state.engineWasActive = active;

  if (state.pendingCreateSelect && next.has(state.pendingCreateSelect)) {
    const target = state.pendingCreateSelect;
    state.pendingCreateSelect = null;
    selectRoot(target, 'auto');
  }
  scheduleRender();
}

/* ---------- streaming ---------- */

let actionsStream = null, tokensStream = null;
function parseFrame(frame) {
  const lines = frame.split('\n');
  let event = null;
  const data = [];
  for (const line of lines) {
    if (line.startsWith(':')) return { event: null, data: null, ping: true };
    if (line.startsWith('event:')) event = line.slice(6).replace(/^ /, '');
    else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
  }
  if (!data.length) return { event, data: null, ping: false };
  return { event, data: data.join('\n'), ping: false };
}
function makeStream({ url, onStart, onReady, onData, onPing, onEnd }) {
  const ctrl = new AbortController();
  let stopped = false;
  (async () => {
    onStart && onStart();
    try {
      const res = await fetch(url, { signal: ctrl.signal, headers: { accept: 'text/event-stream' } });
      if (res.status === 404) { onEnd && onEnd({ idle: true }); return; }
      if (!res.ok || !res.body) throw new Error(`stream failed (${res.status})`);
      onReady && onReady();
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buffer.indexOf('\n\n')) >= 0) {
          const frame = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          const parsed = parseFrame(frame);
          if (parsed.ping) onPing && onPing();
          else if (parsed.data != null) onData && onData(parsed.event, parsed.data);
        }
      }
      onEnd && onEnd({});
    } catch (e) {
      if (!stopped) onEnd && onEnd({ error: e });
    }
  })();
  return { abort() { stopped = true; ctrl.abort(); } };
}
function closeStreams() {
  if (actionsStream) { actionsStream.abort(); actionsStream = null; }
  if (tokensStream) { tokensStream.abort(); tokensStream = null; }
  state.stream.connection = 'idle';
  state.stream.task = null;
  state.stream.action = null;
}
function openActions() {
  actionsStream = makeStream({
    url: ACTIONS_STREAM_URL,
    onStart: () => { state.stream.connection = 'connecting'; scheduleRender(); },
    onReady: () => { state.stream.connection = 'connected'; scheduleRender(); },
    onPing: () => {
      state.stream.lastPingAt = Date.now();
      if (state.stream.connection !== 'connected') { state.stream.connection = 'connected'; scheduleRender(); }
      pulseLive();
    },
    onData: (task, raw) => {
      let text = raw;
      try { const parsed = JSON.parse(raw); if (typeof parsed === 'string') text = parsed; } catch (e) { /* raw */ }
      text = String(text).replace(/\s+/g, ' ').trim();
      if (!text) return;
      if (task && state.tasks.has(task)) state.stream.task = task;
      state.stream.action = { task: state.stream.task, text };
      state.stream.lastChunkAt = Date.now();
      state.stream.connection = 'connected';
      pulseLive();
      scheduleChatRefresh();
      scheduleRender();
    },
    onEnd: (info) => {
      actionsStream = null;
      if (info && info.idle) { state.stream.connection = 'idle'; scheduleRender(); return; }
      state.stream.connection = 'reconnecting';
      scheduleRender();
      if (state.stream.retryTimer) clearTimeout(state.stream.retryTimer);
      state.stream.retryTimer = setTimeout(() => { state.stream.retryTimer = null; refresh(); syncStreams(); }, 2000);
    },
  });
}
function openTokens() {
  tokensStream = makeStream({
    url: TOKENS_STREAM_URL,
    onStart: () => {},
    onReady: () => {},
    onPing: () => {},
    onData: (task, raw) => {
      let text = raw;
      try {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object' && 'chunk' in parsed) text = typeof parsed.chunk === 'string' ? parsed.chunk : JSON.stringify(parsed.chunk);
        else if (typeof parsed === 'string') text = parsed;
      } catch (e) { /* raw */ }
      appendTokens(String(text == null ? '' : text));
    },
    onEnd: () => { tokensStream = null; },
  });
}
function syncStreams() {
  const should = awakeCount() > 0 && !state.error && !document.hidden;
  if (!should) { closeStreams(); return; }
  if (!actionsStream) openActions();
  if (!tokensStream) openTokens();
}
function pulseLive() {
  const dots = [$('activity-dot'), $('chat-strip-dot')].filter(Boolean);
  for (const dot of dots) {
    dot.classList.remove('ping');
    void dot.offsetWidth;
    dot.classList.add('ping');
  }
  clearTimeout(pulseLive.timer);
  pulseLive.timer = setTimeout(() => { for (const dot of dots) dot.classList.remove('ping'); }, 650);
}
function scheduleChatRefresh() {
  if (state.chatRefreshTimer) return;
  state.chatRefreshTimer = setTimeout(() => { state.chatRefreshTimer = null; fetchChat(); }, 500);
}
function appendTokens(text) {
  state.tokens.buffer = (state.tokens.buffer + text).slice(-TOKEN_BUFFER_MAX);
  if (state.tokens.buffer.length > TOKEN_BUFFER_TRIM) state.tokens.buffer = state.tokens.buffer.slice(-TOKEN_BUFFER_TRIM);
  const tape = $('token-tape-text');
  if (tape) tape.textContent = state.tokens.buffer;
}

/* ---------- markdown ---------- */

function renderMarkdown(text) {
  try {
    const clean = DOMPurify.sanitize(marked.parse(String(text || '')), {
      FORBID_TAGS: ['script', 'style', 'iframe', 'object', 'embed', 'form', 'input', 'button'],
      FORBID_ATTR: ['style'],
    });
    const node = el('div', { class: 'report-md' });
    node.innerHTML = clean;
    for (const a of node.querySelectorAll('a')) { a.target = '_blank'; a.rel = 'noopener noreferrer'; }
    return node;
  } catch (e) {
    return el('pre', { class: 'report-md' }, [String(text || '')]);
  }
}

/* ---------- chat ---------- */

function prettyArgs(args) {
  try { return JSON.stringify(args == null ? {} : args, null, 2); } catch (e) { return String(args); }
}
function argCount(args) {
  if (Array.isArray(args)) return args.length;
  if (args && typeof args === 'object') return Object.keys(args).length;
  return 0;
}
function chatRoleLabel(role) {
  const map = { agent: 'Agent', world: 'World', user: 'You', situation: 'Situation' };
  return el('span', { class: `chat-role ${role}`, text: map[role] || 'Agent' });
}
function chatTime(ts) {
  return el('span', { class: 'chat-time', text: timeLabel(ts) });
}
function situationKindLabel(type) {
  if (type === 'question') return 'QUESTION';
  if (type === 'tool-approval') return 'ACTION';
  if (type === 'review') return 'REVIEW';
  return 'NOTICE';
}
function renderSituationCard(payload, pending) {
  const type = payload && payload.type ? String(payload.type) : 'unknown';
  const card = el('div', { class: `situation-card type-${type}${pending ? ' pending' : ''}` });
  const head = el('div', { class: 'situation-head' }, [
    el('span', { class: 'situation-kind', text: situationKindLabel(type) }),
  ]);
  const root = payload && (payload.root != null ? payload.root : payload.task);
  if (root != null && String(root)) head.append(el('span', { class: 'situation-meta', text: String(root) }));
  if (pending) head.append(el('span', { class: 'situation-pending', text: 'awaiting you' }));
  card.append(head);

  if (!payload || type === 'unknown') {
    card.append(el('div', { class: 'situation-primary', text: 'Unsupported situation payload.' }));
    const raw = payload && payload.raw != null ? String(payload.raw) : JSON.stringify(payload, null, 2);
    if (raw) card.append(el('pre', { class: 'situation-raw', text: raw }));
  } else if (type === 'question') {
    card.append(el('div', { class: 'situation-question', text: payload.question == null ? '(no question text)' : String(payload.question) }));
  } else if (type === 'tool-approval') {
    card.append(el('div', { class: 'situation-primary', text: payload.justification == null || String(payload.justification).trim() === '' ? '(no justification)' : String(payload.justification) }));
    const tool = payload.tool != null ? String(payload.tool) : 'tool';
    const args = payload.args == null ? {} : payload.args;
    card.append(el('details', { class: 'situation-tool' }, [
      el('summary', { text: `Tool · ${tool} · ${argCount(args)} args` }),
      el('pre', { text: prettyArgs(args) }),
    ]));
  } else if (type === 'review') {
    const out = payload.output == null ? '' : String(payload.output);
    card.append(out.trim() ? renderMarkdown(out) : el('div', { class: 'ws-empty', text: 'No output text' }));
    if (pending) card.append(el('div', { class: 'situation-hint', text: 'Choose Stop, Retry, or Pivot below.' }));
  } else {
    card.append(el('div', { class: 'situation-primary', text: `Situation type: ${type}` }));
  }

  if (pending && type === 'tool-approval') {
    card.append(el('div', { class: 'situation-actions' }, [
      el('button', {
        class: 'btn tiny primary', type: 'button', text: 'Approve',
        'aria-disabled': String(state.chatDraft.pending || !!state.error),
        onclick: () => approveSituation(),
      }),
    ]));
  }
  return card;
}
function renderWorldMessage(msg, index) {
  const text = String(msg.content || '');
  const expanded = state.chatView.expanded.has(index);
  const long = text.length > WORLD_PREVIEW_CHARS;
  const box = el('div', { class: 'chat-world' });
  box.append(el('pre', { text: long && !expanded ? `${text.slice(0, WORLD_PREVIEW_CHARS)}…` : text }));
  if (long) {
    const btn = el('button', { class: 'chat-world-toggle', type: 'button', text: expanded ? 'Show less' : 'Show more' });
    btn.addEventListener('click', () => {
      if (expanded) state.chatView.expanded.delete(index);
      else state.chatView.expanded.add(index);
      refreshChatNode(index);
    });
    box.append(btn);
  }
  return box;
}
function renderChatMessage(msg, index, pending) {
  const card = el('div', { class: `chat-msg role-${msg.role}${pending ? ' pending' : ''}`, dataset: { index: String(index) } });
  card.append(el('div', { class: 'chat-meta' }, [chatRoleLabel(msg.role), chatTime(msg.timestamp)]));
  if (msg.role === 'situation') {
    card.append(renderSituationCard(situationPayload(msg), pending));
    return card;
  }
  if (msg.role === 'world') {
    card.append(renderWorldMessage(msg, index));
    return card;
  }
  const bubble = el('div', { class: `chat-bubble ${msg.role === 'user' ? 'user-bubble' : 'agent-bubble'}` });
  if (msg.role === 'user') {
    bubble.textContent = String(msg.content || '');
  } else if (String(msg.content || '').trim()) {
    bubble.append(renderMarkdown(msg.content));
  } else {
    bubble.append(el('span', { class: 'chat-empty', text: 'No content' }));
  }
  card.append(bubble);
  return card;
}
function refreshChatNode(index) {
  const list = $('chat-list');
  const msg = state.chat[index];
  if (!list || !msg) return;
  const node = list.querySelector(`.chat-msg[data-index="${index}"]`);
  if (!node) return;
  node.replaceWith(renderChatMessage(msg, index, index === state.chat.length - 1 && msg.role === 'situation'));
}
function renderChat() {
  const list = $('chat-list');
  if (!list) return;
  const msgs = state.chat;
  const prev = state.chatView.prev;
  const identical = prev.length === msgs.length && sameChatPrefix(prev, msgs);
  if (identical) {
    if (!msgs.length) {
      const label = workActive() ? 'Waiting for the first message…' : 'No messages';
      const empty = list.querySelector('.chat-empty-state');
      if (!empty) list.append(el('div', { class: 'chat-empty-state', text: label }));
      else if (empty.textContent !== label) empty.textContent = label;
    }
    if (state.chatView.follow) {
      requestAnimationFrame(() => {
        const body = $('chat-body');
        if (body) body.scrollTop = body.scrollHeight;
      });
    }
    const chip = $('chat-latest');
    if (chip) chip.classList.toggle('hidden', state.chatView.follow);
    return;
  }
  const appendOnly = prev.length && msgs.length > prev.length && sameChatPrefix(prev, msgs);
  if (!appendOnly) {
    list.replaceChildren();
    if (!msgs.length) {
      list.append(el('div', { class: 'chat-empty-state', text: workActive() ? 'Waiting for the first message…' : 'No messages' }));
    } else {
      msgs.forEach((m, i) => list.append(renderChatMessage(m, i, i === msgs.length - 1 && m.role === 'situation')));
    }
  } else {
    for (let i = prev.length; i < msgs.length; i++) {
      const node = renderChatMessage(msgs[i], i, i === msgs.length - 1 && msgs[i].role === 'situation');
      node.classList.add('new');
      list.append(node);
    }
    if (prev.length && prev[prev.length - 1].role === 'situation') refreshChatNode(prev.length - 1);
  }
  state.chatView.prev = msgs.slice();
  const chip = $('chat-latest');
  if (chip) chip.classList.toggle('hidden', state.chatView.follow);
  if (state.chatView.follow) {
    requestAnimationFrame(() => {
      const body = $('chat-body');
      if (body) body.scrollTop = body.scrollHeight;
    });
  }
}
async function approveSituation() {
  if (!isApprovalSituation(pendingSituation())) return;
  await submitChat(null);
}
function submitReview(order) {
  const text = state.chatDraft.text.trim();
  if (order === 'stop') return submitChat(null, 'stop');
  if (order === 'retry') return submitChat(text || null, 'retry');
  if (order === 'pivot' && text) return submitChat(text, 'pivot');
}
async function submitChat(value, order = null) {
  const d = state.chatDraft;
  if (d.pending || state.error) return;
  const review = isReviewSituation(pendingSituation());
  if (review && !order) {
    d.error = 'Choose Stop, Retry, or Pivot first';
    scheduleRender();
    return;
  }
  const effectiveOrder = review ? order : null;
  let message;
  if (value === null) {
    message = null;
  } else {
    const text = String(value != null ? value : d.text).trim();
    if (!text) return;
    message = text;
  }
  d.pending = true;
  d.error = null;
  d.delivered = false;
  scheduleRender();
  try {
    await postChat(message, effectiveOrder);
    d.text = '';
    const input = $('chat-input');
    if (input) input.value = '';
    d.delivered = true;
    clearTimeout(d.timer);
    d.timer = setTimeout(() => { d.delivered = false; scheduleRender(); }, 2500);
    await fetchChat();
  } catch (e) {
    d.error = humanError(e);
  } finally {
    d.pending = false;
    scheduleRender();
  }
}
function submitChatText(e) {
  if (e) e.preventDefault();
  if (isReviewSituation(pendingSituation())) return;
  submitChat(state.chatDraft.text);
}

function selectRoot(id, origin = null, activate = false) {
  const t = state.tasks.get(id);
  if (!t || !isRoot(t)) return;
  const changed = state.selected !== id;
  if (state.find.open) closeFind(false);
  state.selected = id;
  state.selectionOrigin = origin;
  if (state.mapFull) {
    state.mapFull = false;
    $('app').classList.remove('map-full');
    $('map-expand').setAttribute('aria-pressed', 'false');
    $('map-expand').textContent = 'Expand';
  }
  if (changed) {
    state.form.tipDraft = '';
    state.form.runError = null;
    const details = $('ws-output-wrap');
    if (details) details.open = false;
    const content = $('ws-content');
    if (content) content.scrollTop = 0;
    const output = $('ws-output');
    if (output) output.scrollTop = 0;
    state.deleteConfirm = { open: false, taskId: null, pending: false, error: null };
  }
  if (!changed && activate) {
    const input = $('ws-run-input');
    if (input && !input.readOnly && !state.deleteConfirm.open) {
      requestAnimationFrame(() => input.focus({ preventScroll: true }));
    }
  }
  scheduleRender();
}
function closeWorkspace() {
  const origin = state.selectionOrigin;
  const originId = state.selected;
  state.selected = null;
  state.selectionOrigin = null;
  state.form.tipDraft = '';
  state.form.runError = null;
  state.deleteConfirm = { open: false, taskId: null, pending: false, error: null };
  scheduleRender();
  requestAnimationFrame(() => {
    if (origin && origin.nodeType && document.contains(origin) && typeof origin.focus === 'function') { origin.focus({ preventScroll: true }); return; }
    if (originId) {
      const target = document.querySelector(`#graph g.node[data-id="${CSS.escape(originId)}"]`);
      if (target && typeof target.focus === 'function') { target.focus({ preventScroll: true }); return; }
    }
  });
}

function runBlockReason() {
  if (learningCount() > 0) return 'Engine is learning';
  if (awakeCount() > 0) return state.paused ? 'Engine is paused' : 'Engine is running';
  if (pendingSituation()) return 'Resolve the current situation first';
  if (mutationInFlight()) return 'Another change is in progress';
  if (state.error) return 'Backend unreachable';
  return '';
}
function deleteBlockReason(t) {
  if (!isRoot(t)) return 'Only roots can be deleted';
  if (state.deleteConfirm.pending) return 'Deleting…';
  if (learningCount() > 0) return 'Engine is learning';
  if (awakeCount() > 0) return state.paused ? 'Engine is paused' : 'Engine is running';
  if (pendingSituation()) return 'Resolve the current situation first';
  if (mutationInFlight()) return 'Another change is in progress';
  if (state.error) return 'Backend unreachable';
  return '';
}
function paintWorkspaceFooter(t) {
  const footer = $('ws-footer');
  footer.classList.toggle('hidden', !t);
  if (!t) return;
  const confirm = state.deleteConfirm.open && state.deleteConfirm.taskId === t.id;
  $('ws-run').classList.toggle('hidden', confirm);
  $('ws-delete-confirm').classList.toggle('hidden', !confirm);
  if (confirm) {
    $('ws-delete-title').textContent = `Delete "${t.title}"?`;
    $('ws-delete-body').textContent = 'Roots that import it are affected.';
    $('ws-delete-error').textContent = state.deleteConfirm.error || '';
    $('ws-delete-error').classList.toggle('hidden', !state.deleteConfirm.error);
    $('ws-delete-confirm-yes').setAttribute('aria-disabled', String(!!deleteBlockReason(t)));
    return;
  }
  const reason = runBlockReason();
  const deleteReason = deleteBlockReason(t);
  const input = $('ws-run-input');
  if (document.activeElement !== input && input.value !== state.form.tipDraft) input.value = state.form.tipDraft || '';
  input.readOnly = state.mutation.kind === 'run' || !!reason;
  $('ws-run-submit').textContent = state.mutation.kind === 'run' ? 'Running…' : 'Run';
  $('ws-run-submit').setAttribute('aria-disabled', String(!!reason));
  $('ws-run-submit').setAttribute('aria-label', reason ? `Run unavailable: ${reason}` : 'Run');
  $('ws-run-submit').title = reason || 'Run';
  $('ws-delete').setAttribute('aria-disabled', String(!!deleteReason));
  $('ws-delete').setAttribute('aria-label', deleteReason ? `Delete unavailable: ${deleteReason}` : 'Delete this root');
  $('ws-delete').title = deleteReason || 'Delete this root';
  const status = $('ws-run-status');
  status.textContent = state.form.runError || reason || '';
  status.classList.toggle('error', !!state.form.runError);
}

function renderWorkspace() {
  const t = state.selected ? state.tasks.get(state.selected) : null;
  const ws = $('workspace');
  const visible = !!t && state.mode !== 'sandbox';
  ws.setAttribute('aria-hidden', String(!visible));
  ws.toggleAttribute('inert', !visible);
  ws.classList.toggle('hidden', !visible);
  if (!visible) return;
  $('ws-title').textContent = t.title;
  $('ws-intent').textContent = t.task || 'No task text';

  const out = $('ws-output');
  const outText = t.output || '';
  const seen = state.outputSeen.get(t.id);
  if (outText.trim() && seen !== outText) {
    state.outputSeen.set(t.id, outText);
    if (seen != null) {
      out.classList.remove('flash');
      void out.offsetWidth;
      out.classList.add('flash');
      clearTimeout(state.outputTimer);
      state.outputTimer = setTimeout(() => out.classList.remove('flash'), 1400);
    }
  }
  if (state.outputRendered.get(t.id) !== outText) {
    out.replaceChildren();
    if (outText.trim()) out.append(renderMarkdown(outText));
    else out.append(el('div', { class: 'ws-empty', text: 'No output yet' }));
    state.outputRendered.set(t.id, outText);
  }
  const running = t.status === 'awake' || t.status === 'learning';
  const meta = $('ws-output-meta');
  if (meta) meta.textContent = t.hasOutput ? (running ? 'from previous run' : 'saved') : 'none';

  paintWorkspaceFooter(t);
}

async function submitRun() {
  const t = state.selected ? state.tasks.get(state.selected) : null;
  if (!t || !isRoot(t) || runBlockReason()) return;
  const tip = ($('ws-run-input').value || '').trim();
  state.mutation.kind = 'run';
  state.form.runError = null;
  paintWorkspaceFooter(t);
  try {
    if (tip) await putTip(t.title, tip, t.imports);
    await runRoot(t.title);
    await refresh();
    fetchChat();
    $('ws-run-input').value = '';
    state.form.tipDraft = '';
  } catch (e) {
    state.form.runError = `Run failed: ${humanError(e)}`;
  } finally {
    state.mutation.kind = null;
    scheduleRender();
  }
}
function openDeleteConfirm(t) {
  if (!t || deleteBlockReason(t)) { if (t) showToast(deleteBlockReason(t) || 'Delete unavailable'); return; }
  state.deleteConfirm = { open: true, taskId: t.id, pending: false, error: null };
  scheduleRender();
  requestAnimationFrame(() => $('ws-delete-cancel').focus({ preventScroll: true }));
}
async function confirmDelete() {
  const t = state.selected ? state.tasks.get(state.selected) : null;
  if (!t || !state.deleteConfirm.open || deleteBlockReason(t)) return;
  state.deleteConfirm.pending = true;
  state.mutation.kind = 'delete';
  scheduleRender();
  try {
    await deleteRoot(t.title);
    closeWorkspace();
    await refresh();
    showToast(`Deleted ${t.title}`);
  } catch (e) {
    state.deleteConfirm.error = humanError(e);
  } finally {
    state.deleteConfirm.pending = false;
    state.mutation.kind = null;
    scheduleRender();
  }
}

/* ---------- pane focus ---------- */

function focusPane(which, opts = {}) {
  if (which !== 'topology' && which !== 'chat') return;
  if (state.paneFocus === which && !opts.force) return;
  const prev = state.paneFocus;
  state.paneFocus = which;
  applyPaneFocus(prev);
}
function applyPaneFocus(prev) {
  const app = $('app');
  if (!app) return;
  const chatFocused = state.paneFocus === 'chat';
  const body = $('chat-body');
  const wasChat = prev === 'chat';
  if (wasChat && !chatFocused && body && !state.chatView.follow) {
    state.chatView.savedScroll = body.scrollTop;
  }
  const keepScroll = !state.chatView.follow
    ? (!wasChat && chatFocused ? state.chatView.savedScroll : (body ? body.scrollTop : null))
    : null;
  app.classList.toggle('focus-chat', chatFocused);
  app.classList.toggle('focus-topology', !chatFocused);
  const panel = $('chat-panel');
  const strip = $('chat-strip');
  if (panel) panel.classList.toggle('hidden', !chatFocused);
  if (strip) {
    strip.classList.toggle('hidden', chatFocused);
    strip.setAttribute('aria-expanded', String(chatFocused));
  }
  const mapChat = $('map-chat');
  if (mapChat) mapChat.setAttribute('aria-expanded', String(chatFocused));
  const chatTopology = $('chat-topology');
  if (chatTopology) chatTopology.setAttribute('aria-expanded', String(chatFocused));
  const chip = $('chat-latest');
  if (chip) chip.classList.toggle('hidden', state.chatView.follow);

  const animate = prev && prev !== state.paneFocus && !reducedMotion();
  if (animate) {
    state.paneResizing = true;
    clearTimeout(state.paneTransitionTimer);
    state.paneTransitionTimer = setTimeout(() => {
      state.paneResizing = false;
      if (editorEls) paintMap(true);
      if (state.chatView.follow) revealChatEnd();
      else if (keepScroll != null && body) body.scrollTop = keepScroll;
    }, 240);
  } else {
    state.paneResizing = false;
    clearTimeout(state.paneTransitionTimer);
    if (editorEls) requestAnimationFrame(() => paintMap(true));
    if (state.chatView.follow) requestAnimationFrame(() => revealChatEnd());
    else if (keepScroll != null && body) requestAnimationFrame(() => { body.scrollTop = keepScroll; });
  }
  scheduleRender();
}

/* ---------- chat panel ---------- */

function chatLatestSnippet() {
  const msg = state.chat[state.chat.length - 1];
  if (!msg) return workActive() ? 'Waiting for the first message…' : 'No messages yet';
  if (msg.role === 'situation') {
    const p = situationPayload(msg);
    if (p && p.type === 'question') return 'Question awaiting reply';
    if (p && p.type === 'review') return 'Decision needed';
    if (p && p.type === 'tool-approval') return 'Approval needed';
    return 'Situation';
  }
  const text = String(msg.content || '').replace(/\s+/g, ' ').trim();
  return text.length > 96 ? `${text.slice(0, 96)}…` : (text || 'No content');
}

function renderChatPanel() {
  const d = state.chatDraft;
  const tail = pendingSituation();
  const approval = isApprovalSituation(tail);
  const review = isReviewSituation(tail);
  const active = workActive();
  const learning = currentLearningTask();
  const paused = state.paused && !learning;
  const taskId = liveTaskId();

  let dotState = 'idle';
  if (learning) dotState = 'learning';
  else if (paused) dotState = 'paused';
  else if (state.stream.connection === 'reconnecting') dotState = 'reconnecting';
  else if (state.stream.connection === 'connecting') dotState = 'connecting';
  else if (taskId) dotState = 'connected';
  for (const dot of [$('activity-dot'), $('chat-strip-dot')]) {
    if (dot) dot.className = `activity-dot ${dotState}`;
  }

  const taskBtn = $('activity-task');
  const sep = $('activity-sep');
  if (taskBtn) {
    taskBtn.classList.toggle('hidden', !taskId);
    if (taskId) {
      taskBtn.textContent = taskId;
      taskBtn.title = `Open root ${taskId}`;
      taskBtn.setAttribute('aria-disabled', 'false');
    }
  }
  if (sep) sep.classList.toggle('hidden', !taskId);

  const actionText = $('activity-text');
  let action = '';
  if (learning) action = 'Learning…';
  else if (paused) action = 'Paused';
  else if (state.stream.action && state.stream.action.task === taskId) action = state.stream.action.text;
  else if (state.stream.connection === 'reconnecting') action = 'Reconnecting live updates…';
  actionText.textContent = action;
  actionText.classList.toggle('idle', !action);

  const stateEl = $('chat-state');
  if (stateEl) {
    stateEl.textContent = tail
      ? 'decision needed'
      : active
        ? `live · ${state.chat.length} message${state.chat.length === 1 ? '' : 's'}`
        : state.chat.length ? 'completed · report ready' : 'idle';
  }

  const pendingType = tail ? (situationPayload(tail) || {}).type : null;
  const pendingBadge = !!(pendingType && ['question', 'tool-approval', 'review'].includes(pendingType));
  const pendingLabel = pendingType === 'question' ? 'Reply needed' : pendingType === 'review' ? 'Decision needed' : 'Approval needed';
  const stripBadge = $('chat-strip-badge');
  if (stripBadge) stripBadge.classList.toggle('hidden', !pendingBadge);
  const mapBadge = $('map-chat-badge');
  if (mapBadge) mapBadge.classList.toggle('hidden', !pendingBadge);
  const snippet = chatLatestSnippet();
  const strip = $('chat-strip');
  if (strip) {
    strip.setAttribute('aria-label', pendingBadge ? `${pendingLabel}. Open chat` : 'Open chat');
    strip.title = pendingBadge ? pendingLabel : snippet;
  }
  const latest = $('chat-strip-latest');
  if (latest) latest.textContent = snippet;
  const mapChat = $('map-chat');
  if (mapChat) {
    mapChat.title = pendingBadge ? `${pendingLabel} — focus chat` : 'Focus chat';
    mapChat.setAttribute('aria-label', pendingBadge ? `Chat, ${pendingLabel.toLowerCase()}` : 'Chat');
  }

  renderChat();

  const form = $('chat-form');
  if (form) form.classList.toggle('hidden', !active);

  const input = $('chat-input');
  if (document.activeElement !== input && input.value !== d.text) input.value = d.text;
  input.readOnly = d.pending;
  input.disabled = !!state.error;
  input.placeholder = review
    ? 'Add a direction to pivot, or a note to retry…'
    : approval
      ? 'Type a reason to deny, or use Approve…'
      : tail ? 'Reply to the situation…' : 'Steer the running work…';
  const send = $('chat-send');
  send.classList.toggle('hidden', review);
  send.setAttribute('aria-disabled', String(d.pending || !!state.error || !d.text.trim()));
  send.textContent = d.pending ? 'Sending…' : 'Send';
  const approve = $('chat-approve');
  approve.classList.toggle('hidden', !approval);
  approve.setAttribute('aria-disabled', String(d.pending || !!state.error));
  const reviewActions = $('chat-review-actions');
  if (reviewActions) reviewActions.classList.toggle('hidden', !review);
  const stop = $('chat-stop');
  const retry = $('chat-retry');
  const pivot = $('chat-pivot');
  const locked = d.pending || !!state.error;
  if (stop) stop.setAttribute('aria-disabled', String(locked));
  if (retry) retry.setAttribute('aria-disabled', String(locked));
  if (pivot) pivot.setAttribute('aria-disabled', String(locked || !d.text.trim()));
  const status = $('chat-status');
  if (state.error) {
    status.textContent = 'Backend unreachable';
    status.className = 'error';
  } else {
    status.textContent = d.error || (d.pending ? 'Sending…' : d.delivered ? 'Sent' : '');
    status.className = d.error ? 'error' : d.delivered ? 'delivered' : '';
  }
}

/* ---------- topbar ---------- */

function paintMetrics() {
  const m = state.metrics;
  $('metric-actions-full').textContent = String(Math.round(m.actions));
  $('metric-actions-short').textContent = String(Math.round(m.actions));
  $('metric-apm').textContent = (m.apm || 0).toFixed(1);
  $('metrics').classList.toggle('zero', !m.actions);
}
function paintTop() {
  const learning = learningCount();
  const busy = (awakeCount() > 0 || learning > 0) && !state.error && (!state.paused || learning > 0);
  $('brand').classList.toggle('busy', busy);
  const status = $('status');
  status.className = 'status';
  const text = $('status-text');
  if (state.error) { status.classList.add('error'); text.textContent = 'offline'; }
  else if (learning) { status.classList.add('learning'); text.textContent = 'learning'; }
  else if (state.paused) { status.classList.add('paused'); text.textContent = 'paused'; }
  else if (busy) { status.classList.add('busy'); text.textContent = 'working'; }
  else text.textContent = 'connected';
  status.title = state.error || (busy ? 'working' : state.paused ? 'paused' : 'connected');
  const err = $('engine-error');
  if (state.engineError) { err.textContent = state.engineError; err.classList.remove('hidden'); }
  else err.classList.add('hidden');
  paintPause();
  paintStop();
}
function pauseReason() {
  if (learningCount() > 0) return 'Engine is learning';
  if (awakeCount() === 0) return 'Nothing is running';
  if (state.pause.pending) return 'Pausing…';
  if (state.error) return 'Backend unreachable';
  return '';
}
function paintPause() {
  const btn = $('engine-pause');
  const reason = pauseReason();
  const paused = state.paused;
  btn.textContent = paused ? 'Resume' : 'Pause';
  btn.classList.toggle('resume', paused);
  btn.classList.toggle('pending', state.pause.pending);
  btn.setAttribute('aria-disabled', String(!!reason));
  btn.setAttribute('aria-label', reason || (paused ? 'Resume the engine' : 'Pause the engine'));
  btn.title = reason || (paused ? 'Resume the engine' : 'Pause the engine');
}
async function togglePause() {
  if (pauseReason()) return;
  state.pause.pending = true;
  paintPause();
  try {
    await api(state.paused ? RESUME_URL : PAUSE_URL, 'POST');
    await refresh();
  } catch (e) {
    showToast(`Pause failed: ${humanError(e)}`, true);
  } finally {
    state.pause.pending = false;
    scheduleRender();
  }
}
function stopReason() {
  if (state.stop.pending) return 'Stopping…';
  if (awakeCount() === 0 && learningCount() === 0 && !pendingSituation() && !state.paused) return 'Nothing is running';
  if (state.error) return 'Backend unreachable';
  return '';
}
function paintStop() {
  const btn = $('stop-all');
  const reason = stopReason();
  btn.classList.toggle('pending', state.stop.pending);
  btn.setAttribute('aria-disabled', String(!!reason));
  btn.setAttribute('aria-label', reason || 'Stop all running tasks');
  btn.title = reason || 'Stop all running tasks';
}
function openStopConfirm() {
  if (stopReason()) return;
  state.stop.confirming = true;
  $('stop-confirm').classList.remove('hidden');
  $('stop-all').setAttribute('aria-expanded', 'true');
  $('stop-confirm-error').classList.add('hidden');
  requestAnimationFrame(() => $('stop-cancel').focus({ preventScroll: true }));
}
function closeStopConfirm() {
  state.stop.confirming = false;
  state.stop.error = null;
  $('stop-confirm').classList.add('hidden');
  $('stop-all').setAttribute('aria-expanded', 'false');
}
async function confirmStop() {
  if (state.stop.pending) return;
  state.stop.pending = true;
  state.stop.error = null;
  paintStop();
  try {
    await api(CANCEL_URL, 'POST');
    closeStopConfirm();
    await refresh();
  } catch (e) {
    state.stop.error = humanError(e);
    $('stop-confirm-error').textContent = state.stop.error;
    $('stop-confirm-error').classList.remove('hidden');
  } finally {
    state.stop.pending = false;
    scheduleRender();
  }
}

/* ---------- map ---------- */

let editorEls = null;
let zoomBehavior = null;

function orderedRoots() {
  return getRoots().map(t => t.id).sort((a, b) => a.localeCompare(b));
}
function wrapTitle(title, maxChars = LABEL_MAX_CHARS) {
  const words = String(title || '').split(/\s+/).filter(Boolean);
  const lines = [];
  let line = '';
  const push = s => { if (s) lines.push(s); };
  for (let word of words) {
    while (word.length > maxChars) {
      if (line) { push(line); line = ''; }
      push(word.slice(0, maxChars));
      word = word.slice(maxChars);
    }
    if (!word) continue;
    const next = line ? `${line} ${word}` : word;
    if (line && next.length > maxChars) { push(line); line = word; }
    else line = next;
  }
  push(line);
  if (!lines.length) lines.push('');
  return lines;
}
function labelMetrics(title) {
  const lines = wrapTitle(title);
  return { lines, width: Math.max(1, ...lines.map(l => l.length)) * LABEL_CHAR_W, height: lines.length * LABEL_LINE_H };
}
function nodeRadius() { return 26; }
function ballRadius(r) { return Math.max(6, Math.round(r * 0.42)); }
function polygonPath(sides, r) {
  const pts = [];
  for (let i = 0; i < sides; i++) {
    const a = -Math.PI / 2 + i * (Math.PI * 2 / sides);
    pts.push(`${(Math.cos(a) * r).toFixed(2)},${(Math.sin(a) * r).toFixed(2)}`);
  }
  return `M${pts.join('L')}Z`;
}
function corePath(status, r) {
  if (status === 'failing') return polygonPath(3, r);
  if (status === 'learning') return polygonPath(6, r);
  return `M${r},0 A${r},${r} 0 1,1 ${-r},0 A${r},${r} 0 1,1 ${r},0 Z`;
}
function orbitArcPath(r, gapDeg = 44) {
  const a0 = (45 + gapDeg / 2) * Math.PI / 180;
  const a1 = (45 - gapDeg / 2 + 360) * Math.PI / 180;
  const x0 = Math.cos(a0) * r, y0 = Math.sin(a0) * r;
  const x1 = Math.cos(a1) * r, y1 = Math.sin(a1) * r;
  return `M${x0.toFixed(2)},${y0.toFixed(2)} A${r},${r} 0 1 1 ${x1.toFixed(2)},${y1.toFixed(2)}`;
}
function linkCurve(sx, sy, sr, ex, ey, er) {
  const dx = ex - sx, dy = ey - sy;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist, uy = dy / dist;
  const ax = sx + ux * sr, ay = sy + uy * sr;
  const bx = ex - ux * er, by = ey - uy * er;
  const mx = (ax + bx) / 2 - uy * 40, my = (ay + by) / 2 + ux * 40;
  return `M${ax.toFixed(2)},${ay.toFixed(2)} Q${mx.toFixed(2)},${my.toFixed(2)} ${bx.toFixed(2)},${by.toFixed(2)}`;
}

function initMap() {
  const svg = d3.select('#graph');
  const defs = svg.append('defs');
  const marker = defs.append('marker').attr('id', 'arr-root').attr('viewBox', '0 -4 8 8').attr('refX', 7).attr('refY', 0).attr('markerWidth', 7).attr('markerHeight', 7).attr('orient', 'auto');
  marker.append('path').attr('d', 'M0,-4 L8,0 L0,4').attr('fill', '#35d0ff');
  const g = svg.append('g');
  const edgeL = g.append('g').attr('class', 'edge-layer');
  const edgeHitL = g.append('g').attr('class', 'edge-hit-layer');
  const nodeL = g.append('g').attr('class', 'node-layer');
  const gestureL = g.append('g').attr('class', 'gesture-layer');
  const gestureArrow = gestureL.append('path').attr('class', 'gesture-arrow').style('display', 'none');
  const gestureEmpty = gestureL.append('circle').attr('class', 'gesture-empty').attr('r', 11).style('display', 'none');
  editorEls = { svg, g, edgeL, edgeHitL, nodeL, gestureL, gestureArrow, gestureEmpty };
  zoomBehavior = d3.zoom().scaleExtent([0.15, 3]).filter(event => !(state.gesture.mode !== 'idle')).on('zoom', event => {
    state.viewport = event.transform;
    g.attr('transform', event.transform);
  });
  svg.call(zoomBehavior).on('dblclick.zoom', null);
  svg.on('pointerdown', e => { state.editorPointer = { x: e.clientX, y: e.clientY }; });
  svg.on('click', e => {
    if (e.target !== svg.node()) return;
    if (state.editorPointer && Math.hypot(e.clientX - state.editorPointer.x, e.clientY - state.editorPointer.y) > 5) return;
    if (Date.now() < state.gesture.suppressClickUntil) return;
    if (state.selected) { closeWorkspace(); return; }
    if (!topologyLocked()) openCreateForm(e.clientX, e.clientY, [], '');
    else showToast('Topology is locked while work is running', true);
  });
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(() => {
      if (state.paneResizing) return;
      paintMap(true);
    }).observe($('map-view'));
  }
}

function buildLayout() {
  const roots = orderedRoots().map(id => state.tasks.get(id)).filter(Boolean);
  const nodes = new Map();
  if (!roots.length) return { nodes, edges: [], bounds: null };
  const n = roots.length;
  if (n === 1) {
    const t = roots[0];
    nodes.set(t.id, { x: 0, y: 0, r: nodeRadius(), label: labelMetrics(t.title), labelOffset: nodeRadius() + LABEL_GAP });
  } else {
    const R = Math.max(220, n * 72);
    roots.forEach((t, i) => {
      const a = -Math.PI / 2 + (i / n) * Math.PI * 2;
      nodes.set(t.id, { x: Math.cos(a) * R, y: Math.sin(a) * R, r: nodeRadius(), label: labelMetrics(t.title), labelOffset: nodeRadius() + LABEL_GAP });
    });
  }
  const edges = [];
  for (const t of roots) {
    for (const dep of t.imports) {
      if (!nodes.has(dep)) continue;
      edges.push({ source: dep, target: t.id, path: '' });
    }
  }
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of nodes.values()) {
    const lm = p.label;
    minX = Math.min(minX, p.x - Math.max(p.r, lm.width / 2));
    maxX = Math.max(maxX, p.x + Math.max(p.r, lm.width / 2));
    minY = Math.min(minY, p.y - p.r);
    maxY = Math.max(maxY, p.y + p.labelOffset + lm.height);
  }
  for (const e of edges) {
    const s = nodes.get(e.source), t = nodes.get(e.target);
    e.path = linkCurve(s.x, s.y, s.r, t.x, t.y, t.r);
  }
  return { nodes, edges, bounds: { minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY } };
}

function paintMap(forceLayout = false) {
  if (!editorEls) return;
  const roots = orderedRoots().map(id => state.tasks.get(id)).filter(Boolean);
  const sig = roots.map(t => `${t.id}:${t.imports.join(',')}`).join('|');
  const layoutChanged = forceLayout || sig !== state.layout.sig || !state.layout.bounds;
  if (layoutChanged) {
    state.layout = buildLayout();
    state.layout.sig = sig;
    state.fitPending = true;
  }
  const { nodes, edges } = state.layout;
  const selected = state.selected;
  const working = workActive();
  const active = working ? state.root : null;
  const anchor = situationAnchorId();
  const matches = state.find.open && state.find.query.trim() ? state.find.rootMatches : [];
  const gesture = state.gesture;
  const width = $('graph').clientWidth || 800;
  const height = $('graph').clientHeight || 600;
  $('graph').classList.toggle('paused', state.paused);
  $('map-empty').classList.toggle('hidden', roots.length > 0);
  const tail = pendingSituation();
  const tailPayload = situationPayload(tail);
  const tailKind = tailPayload && tailPayload.type ? String(tailPayload.type) : null;
  $('map-status').textContent = `${roots.length} root${roots.length === 1 ? '' : 's'}${active ? ` · active ${active}` : ''}${tailKind ? ` · ${tailKind}` : ''}`;
  $('map-active').classList.toggle('hidden', !active);

  const eJoin = editorEls.edgeL.selectAll('path.edge').data(edges, d => d.source + '>' + d.target);
  eJoin.exit().remove();
  const eEnter = eJoin.enter().append('path').attr('class', 'edge root-link').attr('marker-end', 'url(#arr-root)');
  eJoin.merge(eEnter).attr('d', d => d.path).attr('class', d => {
    const st = state.tasks.get(d.source), tt = state.tasks.get(d.target);
    const cls = ['edge', 'root-link'];
    if (st && st.hasOutput) cls.push('has-output'); else cls.push('no-output');
    if ((st && st.status === 'awake') || (tt && tt.status === 'awake')) cls.push('awake');
    if (matches.includes(d.source) || matches.includes(d.target)) cls.push('match');
    if (gesture.edge && gesture.edge.source === d.source && gesture.edge.target === d.target && gesture.armed) cls.push('armed');
    return cls.join(' ');
  });

  const hitJoin = editorEls.edgeHitL.selectAll('path.edge-hit').data(edges, d => d.source + '>' + d.target);
  hitJoin.exit().remove();
  const hitEnter = hitJoin.enter().append('path').attr('class', 'edge-hit');
  hitEnter.append('title');
  const hitMerged = hitJoin.merge(hitEnter);
  hitMerged.attr('d', d => d.path).attr('data-source', d => d.source).attr('data-target', d => d.target);
  hitMerged.select('title').text(d => {
    const src = state.tasks.get(d.source);
    const freshness = src && src.hasOutput ? `output ${relativeTime(src.timestamp)}` : 'no output yet';
    return `Imports ${d.source} (${freshness}). Hold to remove.`;
  });
  hitMerged.on('pointerenter', (e, d) => {
    if (gesture.mode !== 'idle') return;
    editorEls.edgeL.selectAll('path.edge').filter(x => x.source === d.source && x.target === d.target).classed('hover', true);
  });
  hitMerged.on('pointerleave', (e, d) => {
    editorEls.edgeL.selectAll('path.edge').filter(x => x.source === d.source && x.target === d.target).classed('hover', false);
  });
  hitMerged.on('pointerdown', (e, d) => {
    if (e.button !== 0 || state.form.open || state.link.open) return;
    if (topologyLocked()) return;
    e.stopPropagation();
    beginEdgeGesture(e, d);
  });

  const nJoin = editorEls.nodeL.selectAll('g.node').data(roots, d => d.id);
  nJoin.exit().remove();
  const nEnter = nJoin.enter().append('g').attr('class', 'node kind-root');
  nEnter.append('circle').attr('class', 'halo');
  nEnter.append('circle').attr('class', 'hit');
  nEnter.append('path').attr('class', 'orbit-base');
  nEnter.append('path').attr('class', 'core');
  nEnter.append('circle').attr('class', 'satellite').attr('r', 4);
  nEnter.append('circle').attr('class', 'anchor-ring');
  nEnter.append('circle').attr('class', 'hold-ring');
  nEnter.append('circle').attr('class', 'drop-ring');
  nEnter.append('text').attr('class', 'label').attr('text-anchor', 'middle');
  const nMerged = nJoin.merge(nEnter);
  nMerged.each(function (t) {
    const p = nodes.get(t.id);
    if (!p) return;
    const g = d3.select(this);
    g.attr('transform', `translate(${p.x},${p.y})`);
    g.select('.hit').attr('r', p.r + 8);
    g.select('.halo').attr('r', p.r + 11);
    g.select('.core').attr('d', corePath(t.status, ballRadius(p.r)));
    g.select('.orbit-base').attr('d', orbitArcPath(p.r));
    g.select('.anchor-ring').attr('r', p.r + 13);
    g.select('.satellite').attr('cx', p.r + 12).attr('cy', -p.r - 10);
    const holdR = p.r + 11, circ = 2 * Math.PI * holdR;
    g.select('.hold-ring').attr('r', holdR).attr('stroke-dasharray', `${circ}`).attr('stroke-dashoffset', `${circ}`);
    g.select('.drop-ring').attr('r', p.r + 17);
    const label = g.select('.label').attr('y', p.labelOffset);
    label.selectAll('*').remove();
    p.label.lines.forEach((line, i) => label.append('tspan').attr('x', 0).attr('dy', i === 0 ? 0 : LABEL_LINE_H).text(i < p.label.lines.length - 1 ? `${line} ` : line));
    const classes = ['node', 'kind-root', `status-${t.status}`];
    if (t.id === selected) classes.push('selected');
    if (t.id === active) classes.push('active-root');
    if (t.id === anchor) classes.push('situation');
    if (matches.includes(t.id)) classes.push('match');
    if (state.find.open && state.find.rootMatches[state.find.index] === t.id) classes.push('match-current');
    if (gesture.sourceId === t.id && gesture.mode === 'pending') classes.push('holding');
    if (gesture.sourceId === t.id && gesture.mode === 'drag') classes.push('drag-source');
    if (gesture.mode === 'drag' && gesture.targetId === t.id) classes.push(gesture.targetValid ? 'drop-valid' : 'drop-invalid');
    g.attr('class', classes.join(' '))
      .attr('tabindex', 0)
      .attr('role', 'button')
      .attr('aria-label', `${t.title}. ${t.status}.${t.hasOutput ? ' Output ready.' : ''}`)
      .attr('data-id', t.id);
    g.select('title').remove();
    g.append('title').text(`${t.title}\n${t.task || ''}`);
    g.on('click', e => {
      if (Date.now() < state.gesture.suppressClickUntil) return;
      e.stopPropagation();
      selectRoot(t.id, this, true);
    });
    g.on('pointerdown', e => {
      if (e.button !== 0 || state.form.open || state.link.open) return;
      if (topologyLocked()) return;
      e.stopPropagation();
      beginNodeGesture(e, t.id);
    });
    g.on('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectRoot(t.id, this, true); }
    });
  });
  if (state.fitPending && state.layout.bounds) {
    state.fitPending = false;
    fitMap();
  }
}
function fitMap() {
  const b = state.layout.bounds;
  if (!b) return;
  const w = $('graph').clientWidth || 800;
  const h = $('graph').clientHeight || 600;
  const k = Math.min(w / (b.width + 180), h / (b.height + 180), 1.8);
  const transform = d3.zoomIdentity.translate(w / 2, h / 2).scale(k).translate(-(b.minX + b.maxX) / 2, -(b.minY + b.maxY) / 2);
  applyZoom(transform, false);
}
function applyZoom(transform, animate = true) {
  if (!editorEls) return;
  if (!animate || reducedMotion()) { editorEls.svg.call(zoomBehavior.transform, transform); return; }
  editorEls.svg.transition().duration(300).call(zoomBehavior.transform, transform);
}
function clientPoint(clientX, clientY) {
  const rect = $('graph').getBoundingClientRect();
  return state.viewport.invert([clientX - rect.left, clientY - rect.top]);
}
function nodeAtPoint(gx, gy) {
  let best = null, bestD = Infinity;
  for (const [id, p] of state.layout.nodes) {
    const d = Math.hypot(gx - p.x, gy - p.y);
    if (d <= p.r + 14 && d < bestD) { bestD = d; best = id; }
  }
  return best;
}

/* ---------- gestures ---------- */

function clearGesture() {
  clearTimeout(state.gesture.holdTimer);
  state.gesture = { mode: 'idle', pointerId: null, sourceId: null, targetId: null, edge: null, startX: 0, startY: 0, x: 0, y: 0, holdTimer: null, armed: false, suppressClickUntil: state.gesture.suppressClickUntil || 0, targetValid: false };
  window.removeEventListener('pointermove', onGestureMove, true);
  window.removeEventListener('pointerup', onGestureUp, true);
  window.removeEventListener('pointercancel', onGestureCancel, true);
  if (editorEls) {
    editorEls.gestureArrow.style('display', 'none');
    editorEls.gestureEmpty.style('display', 'none');
  }
}
function beginNodeGesture(e, id) {
  clearGesture();
  state.gesture.mode = 'pending';
  state.gesture.pointerId = e.pointerId;
  state.gesture.sourceId = id;
  state.gesture.startX = e.clientX;
  state.gesture.startY = e.clientY;
  state.gesture.holdTimer = setTimeout(() => {
    if (state.gesture.mode !== 'pending') return;
    state.gesture.mode = 'drag';
    state.gesture.suppressClickUntil = Date.now() + 400;
    paintMap();
  }, HOLD_MS);
  window.addEventListener('pointermove', onGestureMove, true);
  window.addEventListener('pointerup', onGestureUp, true);
  window.addEventListener('pointercancel', onGestureCancel, true);
}
function beginEdgeGesture(e, edge) {
  clearGesture();
  state.gesture.mode = 'edge';
  state.gesture.pointerId = e.pointerId;
  state.gesture.edge = { source: edge.source, target: edge.target };
  state.gesture.startX = e.clientX;
  state.gesture.startY = e.clientY;
  state.gesture.holdTimer = setTimeout(() => {
    if (state.gesture.mode !== 'edge') return;
    state.gesture.armed = true;
    paintMap();
  }, HOLD_MS);
  window.addEventListener('pointermove', onGestureMove, true);
  window.addEventListener('pointerup', onGestureUp, true);
  window.addEventListener('pointercancel', onGestureCancel, true);
}
function onGestureMove(e) {
  const g = state.gesture;
  if (g.mode === 'idle') return;
  const moved = Math.hypot(e.clientX - g.startX, e.clientY - g.startY);
  if (g.mode === 'pending') {
    if (moved > MOVE_SLOP) clearGesture();
    return;
  }
  if (g.mode === 'edge') {
    if (g.armed && moved > 60) clearGesture();
    return;
  }
  if (g.mode === 'drag') {
    e.preventDefault();
    g.x = e.clientX; g.y = e.clientY;
    const pt = clientPoint(e.clientX, e.clientY);
    const targetId = nodeAtPoint(pt[0], pt[1]);
    g.targetId = targetId && targetId !== g.sourceId ? targetId : null;
    const source = state.tasks.get(g.sourceId);
    const target = g.targetId ? state.tasks.get(g.targetId) : null;
    g.targetValid = !!(target && isRoot(target) && source && !target.imports.includes(source.id));
    const sp = state.layout.nodes.get(g.sourceId);
    if (sp && editorEls) {
      const dx = pt[0] - sp.x, dy = pt[1] - sp.y;
      const dist = Math.hypot(dx, dy) || 1;
      const ax = sp.x + (dx / dist) * sp.r, ay = sp.y + (dy / dist) * sp.r;
      editorEls.gestureArrow.attr('d', `M${ax},${ay} L${pt[0]},${pt[1]}`).attr('class', `gesture-arrow${target ? (g.targetValid ? '' : ' invalid') : ''}`).style('display', 'block');
      editorEls.gestureEmpty.style('display', target ? 'none' : 'block').attr('cx', pt[0]).attr('cy', pt[1]);
    }
    paintMap();
  }
}
function onGestureUp() {
  const g = state.gesture;
  if (g.mode === 'drag') {
    const source = g.sourceId, target = g.targetId, valid = g.targetValid;
    clearGesture();
    state.gesture.suppressClickUntil = Date.now() + 400;
    if (target && valid) addImport(target, source);
    else if (!target) openCreateForm(g.x, g.y, [source], '');
    paintMap();
    return;
  }
  if (g.mode === 'edge' && g.armed && g.edge) {
    const edge = g.edge;
    clearGesture();
    removeImport(edge.target, edge.source);
    paintMap();
    return;
  }
  clearGesture();
  paintMap();
}
function onGestureCancel() { clearGesture(); paintMap(); }

async function addImport(targetId, sourceId) {
  const t = state.tasks.get(targetId);
  if (!t || !isRoot(t)) return;
  if (t.imports.includes(sourceId)) { showToast('Already linked'); return; }
  if (mutationInFlight()) { showToast('Another change is in progress'); return; }
  state.mutation.kind = 'link';
  try {
    await putImports(t.title, [...new Set([...t.imports, sourceId])]);
    await refresh();
  } catch (e) {
    showToast(`Link failed: ${humanError(e)}`, true);
  } finally {
    state.mutation.kind = null;
    scheduleRender();
  }
}
async function removeImport(targetId, sourceId) {
  const t = state.tasks.get(targetId);
  if (!t || !isRoot(t)) return;
  if (mutationInFlight()) { showToast('Another change is in progress'); return; }
  state.mutation.kind = 'unlink';
  try {
    await putImports(t.title, t.imports.filter(d => d !== sourceId));
    await refresh();
  } catch (e) {
    showToast(`Unlink failed: ${humanError(e)}`, true);
  } finally {
    state.mutation.kind = null;
    scheduleRender();
  }
}

/* ---------- create / link forms ---------- */

function openCreateForm(clientX, clientY, imports = [], prefill = '') {
  if (topologyLocked()) { showToast('Topology is locked while work is running', true); return; }
  focusPane('topology');
  state.form = { open: true, x: clientX, y: clientY, title: prefill, imports: imports.slice(), error: null, pending: false, tipDraft: state.form.tipDraft, runError: state.form.runError };
  const pane = $('map-pane').getBoundingClientRect();
  const form = $('task-form');
  const w = 320, h = 210;
  form.style.left = `${clamp(clientX - pane.left + 10, 8, Math.max(8, pane.width - w - 8))}px`;
  form.style.top = `${clamp(clientY - pane.top + 10, 8, Math.max(8, pane.height - h - 8))}px`;
  form.classList.remove('hidden');
  $('task-form-input').value = prefill;
  renderFormImports();
  $('task-form-error').classList.add('hidden');
  $('task-form-submit').setAttribute('aria-disabled', 'false');
  requestAnimationFrame(() => $('task-form-input').focus({ preventScroll: true }));
  scheduleRender();
}
function closeCreateForm() {
  state.form.open = false;
  state.form.pending = false;
  $('task-form').classList.add('hidden');
}
function renderFormImports() {
  const box = $('task-form-imports');
  box.replaceChildren();
  for (const dep of state.form.imports) {
    box.append(el('span', { class: 'import-chip' }, [
      el('span', { class: 'import-arrow', text: 'imports' }),
      el('span', { text: dep }),
    ]));
  }
}
async function submitCreateForm() {
  const title = $('task-form-input').value.trim();
  if (!title || state.form.pending) return;
  if (state.tasks.has(title)) {
    state.form.error = 'A root with this intent already exists';
    $('task-form-error').textContent = state.form.error;
    $('task-form-error').classList.remove('hidden');
    return;
  }
  state.form.pending = true;
  $('task-form-submit').setAttribute('aria-disabled', 'true');
  try {
    await createRoot(title, state.form.imports);
    state.pendingCreateSelect = title;
    closeCreateForm();
    await refresh();
  } catch (e) {
    state.form.pending = false;
    state.form.error = humanError(e);
    $('task-form-error').textContent = state.form.error;
    $('task-form-error').classList.remove('hidden');
    $('task-form-submit').setAttribute('aria-disabled', 'false');
  }
}
function openLinkBox() {
  const t = state.selected ? state.tasks.get(state.selected) : null;
  if (!t || !isRoot(t)) return;
  if (topologyLocked()) { showToast('Topology is locked while work is running', true); return; }
  focusPane('topology');
  state.link = { open: true, taskId: t.id, query: '', items: [], index: -1, error: null, pending: false };
  const pane = $('map-pane').getBoundingClientRect();
  const box = $('link-box');
  box.style.left = `${clamp(pane.width / 2 - 160, 8, pane.width - 328)}px`;
  box.style.top = `${clamp(pane.height / 2 - 120, 8, pane.height - 260)}px`;
  $('link-box').classList.remove('hidden');
  $('link-input').value = '';
  renderLinkBox();
  requestAnimationFrame(() => $('link-input').focus({ preventScroll: true }));
}
function closeLinkBox() {
  state.link.open = false;
  $('link-box').classList.add('hidden');
}
function renderLinkBox() {
  const t = state.link.taskId ? state.tasks.get(state.link.taskId) : null;
  const suggest = $('link-suggest');
  suggest.replaceChildren();
  if (!t) return;
  const q = state.link.query.trim().toLowerCase();
  const roots = getRoots().filter(r => r.id !== t.id && (!q || r.title.toLowerCase().includes(q))).slice(0, 30);
  state.link.items = roots;
  state.link.index = clamp(state.link.index, -1, roots.length - 1);
  roots.forEach((r, i) => {
    const linked = t.imports.includes(r.id);
    const b = el('button', {
      class: `link-item${linked ? ' linked' : ''}${i === state.link.index ? ' active' : ''}`,
      type: 'button', role: 'option', 'aria-selected': String(i === state.link.index),
    }, [el('span', { text: r.title }), el('span', { class: 'link-state', text: linked ? 'linked' : '' })]);
    b.addEventListener('click', () => toggleImport(r.id));
    suggest.append(b);
  });
  $('link-hint').textContent = roots.length ? 'Choose a root to toggle its output import' : 'No roots match';
  $('link-error').classList.toggle('hidden', !state.link.error);
  $('link-error').textContent = state.link.error || '';
}
async function toggleImport(depId) {
  const t = state.link.taskId ? state.tasks.get(state.link.taskId) : null;
  if (!t || topologyLocked()) return;
  if (mutationInFlight()) { state.link.error = 'Another change is in progress'; renderLinkBox(); return; }
  const linked = t.imports.includes(depId);
  state.mutation.kind = linked ? 'unlink' : 'link';
  state.link.pending = true;
  try {
    await putImports(t.title, linked ? t.imports.filter(d => d !== depId) : [...new Set([...t.imports, depId])]);
    await refresh();
    state.link.error = null;
  } catch (e) {
    state.link.error = humanError(e);
  } finally {
    state.link.pending = false;
    state.mutation.kind = null;
    renderLinkBox();
    scheduleRender();
  }
}

/* ---------- find ---------- */

function findTotal() { return state.find.rootMatches.length; }
function recomputeFind() {
  const q = state.find.query.trim().toLowerCase();
  if (!q) { state.find.rootMatches = []; state.find.index = 0; return; }
  state.find.rootMatches = getRoots()
    .filter(t => t.title.toLowerCase().includes(q) || (t.task || '').toLowerCase().includes(q))
    .map(t => t.id);
  const total = findTotal();
  state.find.index = total ? clamp(state.find.index, 0, total - 1) : 0;
}
function paintFind() {
  const bar = $('findbar');
  bar.classList.toggle('hidden', !state.find.open);
  if (!state.find.open) return;
  const input = $('find-input');
  if (document.activeElement !== input && input.value !== state.find.query) input.value = state.find.query;
  const count = $('find-count');
  const total = findTotal();
  count.textContent = total ? `${state.find.index + 1}/${total}` : '0';
  count.classList.toggle('zero', !total);
  paintMap();
}
function openFind() {
  if (state.find.open || state.mode === 'sandbox') return;
  focusPane('topology');
  state.find.open = true;
  state.find.returnState = { selected: state.selected, origin: state.selectionOrigin };
  $('findbar').classList.remove('hidden');
  $('find-input').value = '';
  state.find.query = '';
  state.find.rootMatches = [];
  state.find.index = 0;
  paintFind();
  requestAnimationFrame(() => $('find-input').focus({ preventScroll: true }));
}
function closeFind(restore = true) {
  if (!state.find.open) return;
  state.find.open = false;
  $('findbar').classList.add('hidden');
  const rs = state.find.returnState;
  state.find.returnState = null;
  state.find.query = '';
  state.find.rootMatches = [];
  if (restore && rs && rs.selected) {
    state.selected = rs.selected;
    state.selectionOrigin = rs.origin;
  }
  scheduleRender();
}
function moveFind(dir) {
  const total = findTotal();
  if (!total) return;
  state.find.index = (state.find.index + dir + total) % total;
  paintFind();
}
function activateFind() {
  const total = findTotal();
  if (!total) {
    const q = state.find.query.trim();
    if (!q) return;
    closeFind(false);
    openCreateForm(window.innerWidth / 2, window.innerHeight / 2, [], q);
    return;
  }
  const id = state.find.rootMatches[state.find.index];
  closeFind(false);
  if (!id) return;
  selectRoot(id, null);
  requestAnimationFrame(() => {
    const target = document.querySelector(`#graph g.node[data-id="${CSS.escape(id)}"]`);
    if (target && target.scrollIntoView) target.scrollIntoView({ block: 'nearest', inline: 'center' });
  });
  scheduleRender();
}

/* ---------- sandbox ---------- */

function setMode(mode) {
  if (mode !== 'flow' && mode !== 'sandbox') return;
  state.mode = mode;
  if (mode === 'sandbox') {
    const frame = $('sandbox-frame');
    if (!frame.src) frame.src = SANDBOX_URL;
    closeStopConfirm();
    if (state.find.open) closeFind(true);
    if (state.form.open) closeCreateForm();
    if (state.link.open) closeLinkBox();
  }
  $('sandbox').classList.toggle('hidden', mode !== 'sandbox');
  $('sandbox-toggle').setAttribute('aria-pressed', String(mode === 'sandbox'));
  $('sandbox-open').classList.toggle('hidden', mode !== 'sandbox');
  $('sandbox-open').href = SANDBOX_URL;
  document.getElementById('app').classList.toggle('mode-sandbox', mode === 'sandbox');
  scheduleRender();
}

/* ---------- polling ---------- */

let pollAbort = null;
async function refresh() {
  if (pollAbort) pollAbort.abort();
  const controller = new AbortController();
  pollAbort = controller;
  try {
    const res = await fetch(TASKS_URL, { signal: controller.signal, headers: { accept: 'application/json' } });
    if (!res.ok) throw await apiError(res);
    applyEnvelope(await res.json());
  } catch (e) {
    if (e && e.name === 'AbortError') return;
    state.error = humanError(e);
    scheduleRender();
  } finally {
    if (pollAbort === controller) pollAbort = null;
  }
}
async function poll() {
  if (document.hidden) return;
  await refresh();
  if (workActive()) fetchChat();
}

/* ---------- render ---------- */

function render() {
  paintTop();
  paintMetrics();
  paintMap();
  renderWorkspace();
  renderChatPanel();
  paintFind();
  if (state.form.open) $('task-form').classList.remove('hidden');
  if (state.link.open) $('link-box').classList.remove('hidden');
  syncStreams();
}

/* ---------- keys / wiring ---------- */

function typingInField() {
  const a = document.activeElement;
  if (!a) return false;
  return a.tagName === 'INPUT' || a.tagName === 'TEXTAREA' || a.isContentEditable;
}
function onGlobalKey(e) {
  if (e.key === 'Escape') {
    if (state.stop.confirming) { closeStopConfirm(); e.preventDefault(); return; }
    if (state.deleteConfirm.open) { state.deleteConfirm = { open: false, taskId: null, pending: false, error: null }; scheduleRender(); requestAnimationFrame(() => { const b = $('ws-delete'); if (b) b.focus({ preventScroll: true }); }); e.preventDefault(); return; }
    if (state.form.open) { closeCreateForm(); e.preventDefault(); return; }
    if (state.link.open) { closeLinkBox(); e.preventDefault(); return; }
    if (state.find.open) { closeFind(true); e.preventDefault(); return; }
    if (state.mode === 'sandbox') { setMode('flow'); e.preventDefault(); return; }
    if (state.selected) { closeWorkspace(); e.preventDefault(); return; }
  }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'f') { e.preventDefault(); openFind(); return; }
  if (e.key === '/' && !typingInField() && !e.metaKey && !e.ctrlKey && !e.altKey) { e.preventDefault(); openFind(); return; }
  if (typingInField() || state.form.open || state.link.open || state.find.open) return;
  if (state.mode === 'sandbox') return;
  if ((e.key === 'Delete' || e.key === 'Backspace') && state.selected) {
    const t = state.tasks.get(state.selected);
    if (t && isRoot(t)) { e.preventDefault(); openDeleteConfirm(t); }
    return;
  }
  if (e.key.toLowerCase() === 'l' && state.selected) {
    const t = state.tasks.get(state.selected);
    if (t && isRoot(t)) { e.preventDefault(); openLinkBox(); }
  }
}

function wireDom() {
  $('brand').addEventListener('click', () => {
    if (state.mode === 'sandbox') setMode('flow');
    if (state.selected) closeWorkspace();
    fitMap();
    scheduleRender();
  });
  $('brand').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('brand').click(); } });
  $('map-add').addEventListener('click', () => {
    if (topologyLocked()) { showToast('Topology is locked while work is running', true); return; }
    openCreateForm(window.innerWidth / 2, window.innerHeight / 2, [], '');
  });
  $('map-expand').addEventListener('click', () => {
    state.mapFull = !state.mapFull;
    $('app').classList.toggle('map-full', state.mapFull);
    $('map-expand').setAttribute('aria-pressed', String(state.mapFull));
    $('map-expand').textContent = state.mapFull ? 'Exit' : 'Expand';
    if (state.mapFull) focusPane('topology');
    requestAnimationFrame(() => paintMap(true));
  });
  $('map-active').addEventListener('click', () => {
    if (state.root && state.tasks.has(state.root)) { selectRoot(state.root, $('map-active')); fitMap(); }
  });
  $('map-chat').addEventListener('click', () => focusPane('chat'));
  $('chat-topology').addEventListener('click', () => focusPane('topology'));
  $('chat-strip').addEventListener('click', () => focusPane('chat'));
  let topoPointer = null;
  $('topology-pane').addEventListener('pointerdown', e => {
    topoPointer = { x: e.clientX, y: e.clientY };
  }, true);
  $('topology-pane').addEventListener('pointerup', e => {
    if (topoPointer && Math.hypot(e.clientX - topoPointer.x, e.clientY - topoPointer.y) > 8) focusPane('topology');
    topoPointer = null;
  }, true);
  $('topology-pane').addEventListener('click', e => {
    if (e.target.closest('[data-keep-pane]')) return;
    focusPane('topology');
  }, true);
  $('chat-dock').addEventListener('click', e => {
    if (e.target.closest('[data-keep-pane]')) return;
    focusPane('chat');
  }, true);
  $('ws-close').addEventListener('click', closeWorkspace);
  $('ws-run-submit').addEventListener('click', submitRun);
  $('ws-run-input').addEventListener('input', e => { state.form.tipDraft = e.target.value; state.form.runError = null; paintWorkspaceFooter(state.selected ? state.tasks.get(state.selected) : null); });
  $('ws-run-input').addEventListener('keydown', e => { if (e.isComposing || e.keyCode === 229) return; if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submitRun(); } });
  $('ws-delete').addEventListener('click', () => { const t = state.selected ? state.tasks.get(state.selected) : null; if (t) openDeleteConfirm(t); });
  $('ws-delete-cancel').addEventListener('click', () => {
    state.deleteConfirm = { open: false, taskId: null, pending: false, error: null };
    scheduleRender();
    requestAnimationFrame(() => { const b = $('ws-delete'); if (b) b.focus({ preventScroll: true }); });
  });
  $('ws-delete-confirm-yes').addEventListener('click', confirmDelete);
  $('task-form-submit').addEventListener('click', submitCreateForm);
  $('task-form-cancel').addEventListener('click', closeCreateForm);
  $('task-form-input').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); submitCreateForm(); } });
  $('link-cancel').addEventListener('click', closeLinkBox);
  $('link-input').addEventListener('input', e => { state.link.query = e.target.value; state.link.index = -1; renderLinkBox(); });
  $('link-input').addEventListener('keydown', e => {
    if (e.key === 'Escape') { closeLinkBox(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const n = state.link.items.length;
      if (!n) return;
      state.link.index = (state.link.index + (e.key === 'ArrowDown' ? 1 : -1) + n) % n;
      renderLinkBox();
      return;
    }
    if (e.key === 'Enter' && state.link.index >= 0 && state.link.items[state.link.index]) {
      e.preventDefault();
      toggleImport(state.link.items[state.link.index].id);
    }
  });
  $('chat-form').addEventListener('submit', submitChatText);
  $('chat-input').addEventListener('input', e => {
    state.chatDraft.text = e.target.value;
    state.chatDraft.error = null;
    state.chatDraft.delivered = false;
    scheduleRender();
  });
  $('chat-input').addEventListener('keydown', e => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === 'Enter' && !e.shiftKey) {
      if (isReviewSituation(pendingSituation())) return;
      e.preventDefault();
      submitChat(state.chatDraft.text);
    }
  });
  $('chat-stop').addEventListener('click', () => submitReview('stop'));
  $('chat-retry').addEventListener('click', () => submitReview('retry'));
  $('chat-pivot').addEventListener('click', () => submitReview('pivot'));
  $('chat-approve').addEventListener('click', approveSituation);
  $('chat-latest').addEventListener('click', revealChatEnd);
  $('chat-body').addEventListener('scroll', () => {
    const body = $('chat-body');
    if (!body) return;
    const near = body.scrollHeight - body.scrollTop - body.clientHeight < 56;
    const chip = $('chat-latest');
    state.chatView.follow = near;
    if (chip) chip.classList.toggle('hidden', near);
  });
  $('activity-task').addEventListener('click', () => {
    const id = liveTaskId();
    if (id && state.tasks.has(id)) selectRoot(id, $('activity-task'));
  });
  $('engine-pause').addEventListener('click', togglePause);
  $('stop-all').addEventListener('click', () => state.stop.confirming ? closeStopConfirm() : openStopConfirm());
  $('stop-cancel').addEventListener('click', closeStopConfirm);
  $('stop-confirm-yes').addEventListener('click', confirmStop);
  $('sandbox-toggle').addEventListener('click', () => setMode(state.mode === 'sandbox' ? 'flow' : 'sandbox'));
  $('find-input').addEventListener('input', e => { state.find.query = e.target.value; state.find.index = 0; recomputeFind(); paintFind(); });
  $('find-input').addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); activateFind(); }
    else if (e.key === 'ArrowDown' || (e.key === 'Tab' && !e.shiftKey)) { e.preventDefault(); moveFind(1); }
    else if (e.key === 'ArrowUp' || (e.key === 'Tab' && e.shiftKey)) { e.preventDefault(); moveFind(-1); }
    else if (e.key === 'Escape') { e.preventDefault(); closeFind(true); }
  });
  $('find-prev').addEventListener('click', () => moveFind(-1));
  $('find-next').addEventListener('click', () => moveFind(1));
  $('find-close').addEventListener('click', () => closeFind(true));
  document.addEventListener('keydown', onGlobalKey);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) closeStreams();
    else { refresh(); if (workActive()) fetchChat(); syncStreams(); }
  });
  window.addEventListener('resize', () => {
    clearTimeout(window.__resizeTimer);
    window.__resizeTimer = setTimeout(() => paintMap(true), 150);
  });
}

async function boot() {
  wireDom();
  initMap();
  focusPane('topology', { force: true });
  render();
  await refresh();
  await fetchChat();
  render();
  setInterval(poll, POLL_INTERVAL);
}
boot();
