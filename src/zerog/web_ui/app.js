import { renderMarkdown } from "/static/markdown.js";

const STORAGE_THEME = "zerog.web.theme";
const STORAGE_SIDEBAR = "zerog.web.sidebarCollapsed";

const els = {
  app: document.getElementById("app"),
  sidebar: document.getElementById("sidebar"),
  newChatBtn: document.getElementById("new-chat-btn"),
  threadSearch: document.getElementById("thread-search"),
  threadList: document.getElementById("thread-list"),
  serverIndicator: document.getElementById("server-indicator"),
  serverIndicatorText: document.getElementById("server-indicator-text"),
  sidebarStatsBtn: document.getElementById("sidebar-stats-btn"),
  toggleSidebarBtn: document.getElementById("toggle-sidebar-btn"),
  activeThreadTitle: document.getElementById("active-thread-title"),
  renameThreadBtn: document.getElementById("rename-thread-btn"),
  modelSelect: document.getElementById("model-select"),
  modePill: document.getElementById("mode-pill"),
  topbarMetrics: document.getElementById("topbar-metrics"),
  toggleStatsBtn: document.getElementById("toggle-stats-btn"),
  toggleStatusBtn: document.getElementById("toggle-status-btn"),
  themeToggleBtn: document.getElementById("theme-toggle-btn"),
  chatScroll: document.getElementById("chat-scroll"),
  emptyState: document.getElementById("empty-state"),
  emptySubtitle: document.getElementById("empty-subtitle"),
  emptyStatsBtn: document.getElementById("empty-stats-btn"),
  emptyStatusBtn: document.getElementById("empty-status-btn"),
  chatMessages: document.getElementById("chat-messages"),
  toastBar: document.getElementById("toast-bar"),
  dropOverlay: document.getElementById("drop-overlay"),
  attachmentChips: document.getElementById("attachment-chips"),
  promptInput: document.getElementById("prompt-input"),
  fileInput: document.getElementById("file-input"),
  attachBtn: document.getElementById("attach-btn"),
  thoughtsToggle: document.getElementById("thoughts-toggle"),
  workspaceChip: document.getElementById("workspace-chip"),
  sendBtn: document.getElementById("send-btn"),
  stopBtn: document.getElementById("stop-btn"),
  drawer: document.getElementById("drawer"),
  tabStats: document.getElementById("tab-stats"),
  tabStatus: document.getElementById("tab-status"),
  drawerRefreshBtn: document.getElementById("drawer-refresh-btn"),
  drawerCloseBtn: document.getElementById("drawer-close-btn"),
  drawerStats: document.getElementById("drawer-stats"),
  drawerStatus: document.getElementById("drawer-status"),
};

const state = {
  runtime: null,
  threads: [],
  activeThread: null,
  activeTelemetry: [],
  pendingAttachments: [],
  streaming: false,
  abortController: null,
  drawerTab: "stats",
  drawerOpen: false,
  statsFilterBackend: "",
  statsFilterModel: "",
  toastTimer: null,
};

function fmtInt(value) {
  const n = Number(value || 0);
  return Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") : "0";
}

function fmtCompact(value) {
  const n = Number(value || 0);
  if (!Number.isFinite(n)) return "0";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(n >= 10_000 ? 0 : 1)}k`;
  return String(Math.round(n));
}

function fmtRelativeTime(iso) {
  if (!iso) return "";
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "";
  const diffSec = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (diffSec < 60) return "now";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h`;
  return `${Math.floor(diffSec / 86400)}d`;
}

function showToast(message) {
  els.toastBar.textContent = message;
  els.toastBar.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    els.toastBar.hidden = true;
  }, 4500);
}

async function apiJson(url, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (options.body !== undefined && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const resp = await fetch(url, { ...options, headers });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data;
}

function setTheme(theme) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem(STORAGE_THEME, next);
  } catch {
    // ignore storage errors
  }
}

function initTheme() {
  let saved = null;
  try {
    saved = localStorage.getItem(STORAGE_THEME);
  } catch {
    saved = null;
  }
  if (saved === "light" || saved === "dark") {
    setTheme(saved);
    return;
  }
  const prefersLight = window.matchMedia?.("(prefers-color-scheme: light)")?.matches;
  setTheme(prefersLight ? "light" : "dark");
}

function setSidebarCollapsed(collapsed) {
  els.app.classList.toggle("sidebar-collapsed", collapsed);
  try {
    localStorage.setItem(STORAGE_SIDEBAR, collapsed ? "1" : "0");
  } catch {
    // ignore storage errors
  }
}

function initSidebar() {
  if (window.innerWidth <= 960) {
    setSidebarCollapsed(true);
    return;
  }
  let collapsed = false;
  try {
    collapsed = localStorage.getItem(STORAGE_SIDEBAR) === "1";
  } catch {
    collapsed = false;
  }
  setSidebarCollapsed(collapsed);
}

function scrollToBottom(force = false) {
  const el = els.chatScroll;
  const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 140;
  if (force || nearBottom) {
    el.scrollTop = el.scrollHeight;
  }
}

function updateTopbarMetrics() {
  const rt = state.runtime;
  if (!rt) {
    els.topbarMetrics.textContent = "";
    return;
  }
  const parts = [];
  if (rt.ctx_size) {
    parts.push(`ctx ${Math.round(rt.ctx_size / 1024)}k`);
  }
  const lastRec = state.activeTelemetry[state.activeTelemetry.length - 1];
  if (lastRec) {
    if (lastRec.prompt_tokens > 0) {
      const hit = Math.round((lastRec.cached_tokens / lastRec.prompt_tokens) * 100);
      parts.push(`hit ${hit}%`);
    }
    const speed = lastRec.decode_tps || (lastRec.duration_s > 0 && lastRec.candidates_tokens > 0 ? lastRec.candidates_tokens / lastRec.duration_s : null);
    if (speed) {
      parts.push(`${speed.toFixed(1)} t/s`);
    }
  }
  els.topbarMetrics.textContent = parts.join(" · ");
}

function applyRuntimeState(rt) {
  state.runtime = rt;
  els.modePill.textContent = rt.mode;
  els.modePill.classList.toggle("auto", rt.mode === "auto");
  els.thoughtsToggle.checked = Boolean(rt.show_thoughts);

  const ws = rt.workspaces?.[0] || "";
  els.workspaceChip.textContent = ws ? ws.split("/").slice(-2).join("/") : "";
  els.workspaceChip.title = ws;

  els.emptySubtitle.textContent = `${rt.model} · ${rt.backend}${rt.backend === "litert" ? `:${rt.litert_backend}` : ` @ ${rt.base_url}`}`;
  els.renameThreadBtn.hidden = !rt.conversation_id;

  const dot = els.serverIndicator.querySelector(".status-dot");
  if (dot) {
    dot.dataset.state = rt.server_reachable ? "online" : "offline";
  }
  els.serverIndicatorText.textContent = rt.server_reachable
    ? `${rt.model}`
    : `${rt.backend} offline`;

  if (state.activeThread && state.activeThread.conversation_id === rt.conversation_id) {
    els.activeThreadTitle.textContent = state.activeThread.title;
  } else if (!rt.conversation_id) {
    els.activeThreadTitle.textContent = "New conversation";
  }
  updateTopbarMetrics();
}

function setStreaming(active) {
  state.streaming = active;
  els.sendBtn.hidden = active;
  els.stopBtn.hidden = !active;
  els.newChatBtn.disabled = active;
  els.modelSelect.disabled = active;
}

function renderThreadList() {
  els.threadList.textContent = "";
  const activeId = state.runtime?.conversation_id;
  if (!state.threads.length) {
    const empty = document.createElement("div");
    empty.className = "thread-empty";
    empty.textContent = els.threadSearch.value.trim()
      ? "No matching threads."
      : "No saved threads yet.";
    els.threadList.appendChild(empty);
    return;
  }

  for (const item of state.threads) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "thread-item";
    btn.setAttribute("role", "listitem");
    if (item.conversation_id === activeId) {
      btn.classList.add("active");
    }

    const title = document.createElement("div");
    title.className = "thread-item-title truncate";
    title.textContent = item.title || item.conversation_id.slice(0, 8);

    const meta = document.createElement("div");
    meta.className = "thread-item-meta";
    const modelSpan = document.createElement("span");
    modelSpan.className = "thread-item-model";
    modelSpan.textContent = item.model || item.backend || "session";
    const infoSpan = document.createElement("span");
    infoSpan.className = "thread-item-stats";
    const pieces = [];
    if (item.turns > 0) pieces.push(`${item.turns}t`);
    if (item.total_tokens > 0) pieces.push(fmtCompact(item.total_tokens));
    const rel = fmtRelativeTime(item.last_timestamp);
    if (rel) pieces.push(rel);
    infoSpan.textContent = pieces.join(" · ");

    meta.append(modelSpan, infoSpan);
    btn.append(title, meta);
    btn.addEventListener("click", () => {
      if (state.streaming) {
        showToast("Stop the active generation before switching threads.");
        return;
      }
      openThread(item.conversation_id);
      if (window.innerWidth <= 960) {
        setSidebarCollapsed(true);
      }
    });
    els.threadList.appendChild(btn);
  }
}

async function loadThreads() {
  const q = els.threadSearch.value.trim();
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  const queryStr = params.toString();
  try {
    const data = await apiJson(`/api/threads${queryStr ? `?${queryStr}` : ""}`);
    state.threads = data.threads || [];
    renderThreadList();
  } catch (err) {
    showToast(`Failed to load threads: ${err.message}`);
  }
}

async function loadModels() {
  try {
    const catalog = await apiJson("/api/models");
    els.modelSelect.textContent = "";
    const entries = catalog.entries || [];
    const activeId = state.runtime?.model_id;
    let matched = false;
    for (const entry of entries) {
      const opt = document.createElement("option");
      opt.value = entry.id;
      const suffix = entry.status === "loaded" ? " *" : "";
      opt.textContent = `${entry.id}${suffix}`;
      if (entry.active || (activeId && entry.id === activeId)) {
        opt.selected = true;
        matched = true;
      }
      els.modelSelect.appendChild(opt);
    }
    if (!matched && state.runtime?.model) {
      const opt = document.createElement("option");
      opt.value = state.runtime.model_id || state.runtime.model;
      opt.textContent = state.runtime.model;
      opt.selected = true;
      els.modelSelect.prepend(opt);
    }
  } catch (err) {
    showToast(`Failed to load models: ${err.message}`);
  }
}

function formatTurnStats(rec) {
  if (!rec) return "";
  const parts = [];
  if (rec.duration_s !== undefined && rec.duration_s !== null) {
    parts.push(`${Number(rec.duration_s).toFixed(2)}s`);
  }
  if (rec.usage_reported === false) {
    parts.push("tokens N/A");
    return parts.join(" · ");
  }
  const prompt = Number(rec.prompt_tokens || 0);
  const cached = Number(rec.cached_tokens || 0);
  const cand = Number(rec.candidates_tokens || 0);
  const thoughts = Number(rec.thoughts_tokens || 0);
  if (prompt > 0) {
    const hit = ((cached / prompt) * 100).toFixed(1);
    parts.push(`prompt ${fmtInt(prompt)} (hit ${hit}%)`);
  }
  if (cand > 0) {
    parts.push(`out ${fmtInt(cand)}`);
  }
  if (thoughts > 0) {
    parts.push(`think ${fmtInt(thoughts)}`);
  }
  if (rec.prefill_tps) {
    parts.push(`pp ${Number(rec.prefill_tps).toFixed(1)} t/s`);
  }
  if (rec.decode_tps) {
    parts.push(`tg ${Number(rec.decode_tps).toFixed(1)} t/s`);
  } else if (rec.duration_s > 0 && cand > 0) {
    parts.push(`~${(cand / rec.duration_s).toFixed(1)} t/s wall`);
  }
  if (rec.ttft_s) {
    parts.push(`TTFT ${Number(rec.ttft_s).toFixed(2)}s`);
  }
  return parts.join(" · ");
}

function buildFoldBox({ label, statusLabel, bodyText, isError = false, open = false, args = "", result = "", error = "" }) {
  const details = document.createElement("details");
  details.className = isError ? "fold-box tool-error" : "fold-box";
  details.open = open;

  const summary = document.createElement("summary");
  const titleSpan = document.createElement("span");
  titleSpan.textContent = label;
  const statusSpan = document.createElement("span");
  statusSpan.className = "tool-label";
  statusSpan.textContent = statusLabel || "";
  summary.append(titleSpan, statusSpan);
  details.appendChild(summary);

  const body = document.createElement("div");
  body.className = "fold-box-body";
  if (args || result || error) {
    if (args) {
      const h = document.createElement("div");
      h.className = "tool-section-title";
      h.textContent = "Arguments";
      const p = document.createElement("div");
      p.textContent = args;
      body.append(h, p);
    }
    if (result) {
      const h = document.createElement("div");
      h.className = "tool-section-title";
      h.textContent = "Result";
      const p = document.createElement("div");
      p.textContent = result;
      body.append(h, p);
    }
    if (error) {
      const h = document.createElement("div");
      h.className = "tool-section-title";
      h.textContent = "Error";
      const p = document.createElement("div");
      p.textContent = error;
      body.append(h, p);
    }
  } else {
    body.textContent = bodyText || "";
  }
  details.appendChild(body);
  return { details, statusSpan, body };
}

function appendMediaPreviews(container, text) {
  const matches = new Set();
  const regex = /(?:assets\/generated\/|\/[^\s"'`<>]+\/assets\/generated\/)[^\s"'`<>()]+\.(?:png|jpg|jpeg|webp|gif|wav|glb)/gi;
  for (const m of String(text || "").matchAll(regex)) {
    matches.add(m[0]);
  }
  if (!matches.size) return;

  const rootWs = state.runtime?.workspaces?.[0] || "";
  const wrap = document.createElement("div");
  wrap.className = "media-preview";
  for (const rawPath of matches) {
    const absPath = rawPath.startsWith("/") ? rawPath : (rootWs ? `${rootWs}/${rawPath}` : rawPath);
    const url = `/api/media?path=${encodeURIComponent(absPath)}`;
    const lower = rawPath.toLowerCase();
    if (lower.endsWith(".wav")) {
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.src = url;
      wrap.appendChild(audio);
    } else if (lower.endsWith(".glb")) {
      const link = document.createElement("a");
      link.href = url;
      link.className = "btn btn-outline btn-xs";
      link.textContent = `Download ${rawPath.split("/").pop()}`;
      wrap.appendChild(link);
    } else {
      const img = document.createElement("img");
      img.src = url;
      img.alt = rawPath.split("/").pop() || "generated media";
      img.loading = "lazy";
      wrap.appendChild(img);
    }
  }
  container.appendChild(wrap);
}

function createAssistantContainer() {
  const wrapper = document.createElement("article");
  wrapper.className = "message message-assistant";

  const role = document.createElement("div");
  role.className = "message-role";
  role.textContent = "zerog";

  const timeline = document.createElement("div");
  timeline.className = "message-timeline";
  const mediaSlot = document.createElement("div");
  const errorSlot = document.createElement("div");
  const stats = document.createElement("div");
  stats.className = "turn-stats";

  wrapper.append(role, timeline, mediaSlot, errorSlot, stats);
  els.chatMessages.appendChild(wrapper);
  return { wrapper, timeline, mediaSlot, errorSlot, stats };
}

function createUserMessage(text, attachmentNames = []) {
  const wrapper = document.createElement("article");
  wrapper.className = "message message-user";
  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  bubble.textContent = text;
  wrapper.appendChild(bubble);
  if (attachmentNames.length) {
    const chips = document.createElement("div");
    chips.className = "attachment-chips";
    for (const name of attachmentNames) {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = name;
      chips.appendChild(chip);
    }
    wrapper.appendChild(chips);
  }
  els.chatMessages.appendChild(wrapper);
}

function renderMessages(messages, telemetryRecords = []) {
  els.chatMessages.textContent = "";
  let assistantIdx = 0;
  for (const msg of messages) {
    if (msg.role === "system") {
      const sys = document.createElement("div");
      sys.className = "message-system";
      sys.textContent = msg.content || "compacted";
      els.chatMessages.appendChild(sys);
      continue;
    }
    if (msg.role === "user") {
      createUserMessage(msg.content || "");
      continue;
    }
    if (msg.role === "assistant") {
      const slot = createAssistantContainer();
      const parts = Array.isArray(msg.parts) && msg.parts.length
        ? msg.parts
        : [
            ...(msg.thoughts ? [{ type: "thought", text: msg.thoughts }] : []),
            ...(msg.tool_calls || []).map((tc) => ({ type: "tool", ...tc })),
            ...(msg.content ? [{ type: "text", text: msg.content }] : []),
          ];

      const previewSources = [];
      for (const part of parts) {
        if (part.type === "thought" && part.text) {
          slot.timeline.appendChild(
            buildFoldBox({
              label: "Thoughts",
              statusLabel: `${fmtInt(part.text.length)} chars`,
              bodyText: part.text,
              open: false,
            }).details,
          );
        } else if (part.type === "tool") {
          slot.timeline.appendChild(
            buildFoldBox({
              label: `Tool: ${part.name}`,
              statusLabel: part.status || (part.error ? "error" : "done"),
              args: part.args || "",
              result: part.result || "",
              error: part.error || "",
              isError: Boolean(part.error),
            }).details,
          );
        } else if (part.type === "text" && part.text) {
          const body = document.createElement("div");
          body.className = "md-body";
          body.innerHTML = renderMarkdown(part.text);
          slot.timeline.appendChild(body);
          previewSources.push(part.text);
        }
      }
      if (previewSources.length) {
        appendMediaPreviews(slot.mediaSlot, previewSources.join("\n"));
      }
      if (msg.error) {
        const err = document.createElement("div");
        err.className = "message-error";
        err.textContent = msg.error;
        slot.errorSlot.appendChild(err);
      }
      const rec = telemetryRecords[assistantIdx];
      if (rec) {
        slot.stats.textContent = formatTurnStats(rec);
      }
      assistantIdx += 1;
    }
  }
  els.emptyState.hidden = messages.length > 0;
  scrollToBottom(true);
}

function renderAttachmentChips() {
  els.attachmentChips.textContent = "";
  if (!state.pendingAttachments.length) {
    els.attachmentChips.hidden = true;
    return;
  }
  els.attachmentChips.hidden = false;
  state.pendingAttachments.forEach((att, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = att.name;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.title = "Remove attachment";
    rm.textContent = "×";
    rm.addEventListener("click", () => {
      state.pendingAttachments.splice(idx, 1);
      renderAttachmentChips();
    });
    chip.appendChild(rm);
    els.attachmentChips.appendChild(chip);
  });
}

async function uploadFiles(fileList) {
  for (const file of fileList) {
    try {
      const contentBase64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
          const result = String(reader.result || "");
          const comma = result.indexOf(",");
          resolve(comma === -1 ? result : result.slice(comma + 1));
        };
        reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
        reader.readAsDataURL(file);
      });
      const uploaded = await apiJson("/api/attachments", {
        method: "POST",
        body: JSON.stringify({
          filename: file.name,
          content_base64: contentBase64,
        }),
      });
      state.pendingAttachments.push(uploaded);
      renderAttachmentChips();
    } catch (err) {
      showToast(`Attachment error (${file.name}): ${err.message}`);
    }
  }
}

async function openThread(conversationId) {
  try {
    const data = await apiJson(`/api/threads/${encodeURIComponent(conversationId)}?activate=1`);
    state.activeThread = data.thread || { conversation_id: conversationId, title: conversationId.slice(0, 8) };
    state.activeTelemetry = data.telemetry || [];
    if (data.state) {
      applyRuntimeState(data.state);
    }
    els.activeThreadTitle.textContent = state.activeThread.title;
    els.renameThreadBtn.hidden = false;
    renderMessages(data.messages || [], state.activeTelemetry);
    if (data.history_error) {
      showToast(`Could not load full transcript: ${data.history_error}`);
    }
    renderThreadList();
    if (state.drawerOpen && state.drawerTab === "stats") {
      loadStats();
    }
  } catch (err) {
    showToast(`Failed to open thread: ${err.message}`);
  }
}

async function startNewChat() {
  try {
    const rt = await apiJson("/api/threads", { method: "POST", body: "{}" });
    state.activeThread = null;
    state.activeTelemetry = [];
    state.pendingAttachments = [];
    renderAttachmentChips();
    applyRuntimeState(rt);
    renderMessages([], []);
    renderThreadList();
    els.promptInput.focus();
  } catch (err) {
    showToast(`Failed to start new chat: ${err.message}`);
  }
}

async function renameActiveThread() {
  const convId = state.runtime?.conversation_id;
  if (!convId) return;
  const current = state.activeThread?.custom_title || state.activeThread?.title || "";
  const next = window.prompt("Rename thread (leave empty to reset):", current);
  if (next === null) return;
  try {
    const data = await apiJson(`/api/threads/${encodeURIComponent(convId)}`, {
      method: "PATCH",
      body: JSON.stringify({ title: next }),
    });
    state.activeThread = data.thread;
    els.activeThreadTitle.textContent = data.thread.title;
    loadThreads();
  } catch (err) {
    showToast(`Rename failed: ${err.message}`);
  }
}

function buildApprovalCard(payload, slot) {
  const card = document.createElement("div");
  card.className = "approval-card";
  card.dataset.approvalId = payload.id;

  const title = document.createElement("div");
  title.className = "approval-title";
  title.textContent = `Permission requested: ${payload.tool_name}`;
  card.appendChild(title);

  if (payload.args_summary) {
    const pre = document.createElement("pre");
    pre.className = "approval-args";
    pre.textContent = payload.args_summary;
    card.appendChild(pre);
  }

  const actions = document.createElement("div");
  actions.className = "approval-actions";

  const statusText = document.createElement("span");
  statusText.className = "approval-status";

  const decide = async (decision) => {
    for (const b of actions.querySelectorAll("button")) {
      b.disabled = true;
    }
    try {
      await apiJson(`/api/approvals/${encodeURIComponent(payload.id)}`, {
        method: "POST",
        body: JSON.stringify({ decision }),
      });
      statusText.textContent = `Decision: ${decision}`;
    } catch (err) {
      statusText.textContent = `Error: ${err.message}`;
    }
  };

  const allowBtn = document.createElement("button");
  allowBtn.type = "button";
  allowBtn.className = "btn btn-primary btn-xs";
  allowBtn.textContent = "Allow once";
  allowBtn.addEventListener("click", () => decide("allow"));

  const alwaysBtn = document.createElement("button");
  alwaysBtn.type = "button";
  alwaysBtn.className = "btn btn-outline btn-xs";
  alwaysBtn.textContent = "Always allow tool";
  alwaysBtn.addEventListener("click", () => decide("always"));

  const denyBtn = document.createElement("button");
  denyBtn.type = "button";
  denyBtn.className = "btn btn-danger btn-xs";
  denyBtn.textContent = "Deny";
  denyBtn.addEventListener("click", () => decide("deny"));

  actions.append(allowBtn, alwaysBtn, denyBtn, statusText);
  card.appendChild(actions);
  slot.timeline.appendChild(card);
  return { card, actions, statusText };
}

async function sendPrompt() {
  if (state.streaming) return;
  const prompt = els.promptInput.value.trim();
  if (!prompt) return;

  const attachments = [...state.pendingAttachments];
  state.pendingAttachments = [];
  renderAttachmentChips();
  els.promptInput.value = "";
  autoResizePrompt();

  els.emptyState.hidden = true;
  createUserMessage(prompt, attachments.map((a) => a.name));
  const assistant = createAssistantContainer();
  const initialCursor = document.createElement("div");
  initialCursor.className = "md-body streaming-cursor";
  assistant.timeline.appendChild(initialCursor);
  scrollToBottom(true);

  let allText = "";
  let activeThought = null; // { box, text }
  let activeText = null; // { el, text }
  let cursorEl = initialCursor;
  const toolBoxes = new Map();
  const approvalCards = new Map();

  const clearCursor = () => {
    if (cursorEl) {
      cursorEl.classList.remove("streaming-cursor");
      if (!cursorEl.innerHTML && cursorEl === initialCursor) {
        cursorEl.remove();
      }
      cursorEl = null;
    }
  };

  const finalizeActiveThought = () => {
    if (activeThought) {
      activeThought.box.statusSpan.textContent = `${fmtInt(activeThought.text.length)} chars`;
      activeThought = null;
    }
  };

  const abortController = new AbortController();
  state.abortController = abortController;
  setStreaming(true);

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: abortController.signal,
      body: JSON.stringify({
        prompt,
        attachments: attachments.map((a) => a.path),
        conversation_id: state.runtime?.conversation_id || null,
      }),
    });

    if (!resp.ok || !resp.body) {
      const errData = await resp.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handleEvent = (eventName, data) => {
      if (eventName === "meta") {
        if (data.conversation_id) {
          state.runtime = { ...(state.runtime || {}), conversation_id: data.conversation_id };
          els.renameThreadBtn.hidden = false;
        }
      } else if (eventName === "thought") {
        const delta = data.delta || "";
        if (!delta) return;
        clearCursor();
        activeText = null;
        if (!activeThought) {
          const box = buildFoldBox({
            label: "Thoughts",
            statusLabel: "streaming",
            bodyText: delta,
            open: Boolean(state.runtime?.show_thoughts),
          });
          assistant.timeline.appendChild(box.details);
          activeThought = { box, text: delta };
        } else {
          activeThought.text += delta;
          activeThought.box.body.textContent = activeThought.text;
          activeThought.box.statusSpan.textContent = `${fmtInt(activeThought.text.length)} chars`;
        }
        scrollToBottom(false);
      } else if (eventName === "text") {
        const delta = data.delta || "";
        if (!delta) return;
        finalizeActiveThought();
        allText += delta;
        if (!activeText) {
          clearCursor();
          const bodyEl = document.createElement("div");
          bodyEl.className = "md-body streaming-cursor";
          assistant.timeline.appendChild(bodyEl);
          activeText = { el: bodyEl, text: delta };
          cursorEl = bodyEl;
        } else {
          activeText.text += delta;
        }
        activeText.el.innerHTML = renderMarkdown(activeText.text);
        scrollToBottom(false);
      } else if (eventName === "tool_call") {
        clearCursor();
        finalizeActiveThought();
        activeText = null;
        const key = data.id || `${data.name}-${toolBoxes.size}`;
        const box = buildFoldBox({
          label: `Tool: ${data.name}`,
          statusLabel: "running",
          args: data.args || "",
        });
        toolBoxes.set(key, { box, name: data.name, args: data.args || "" });
        assistant.timeline.appendChild(box.details);
        scrollToBottom(false);
      } else if (eventName === "tool_result") {
        const key = data.id;
        const existing = key && toolBoxes.get(key);
        if (existing) {
          const updated = buildFoldBox({
            label: `Tool: ${data.name || existing.name}`,
            statusLabel: data.error ? "error" : "done",
            args: existing.args,
            result: data.result || "",
            error: data.error || "",
            isError: Boolean(data.error),
          });
          existing.box.details.replaceWith(updated.details);
          toolBoxes.set(key, { box: updated, name: data.name || existing.name, args: existing.args });
        } else {
          clearCursor();
          finalizeActiveThought();
          activeText = null;
          assistant.timeline.appendChild(
            buildFoldBox({
              label: `Tool: ${data.name}`,
              statusLabel: data.error ? "error" : "done",
              result: data.result || "",
              error: data.error || "",
              isError: Boolean(data.error),
            }).details,
          );
        }
        scrollToBottom(false);
      } else if (eventName === "approval_request") {
        clearCursor();
        finalizeActiveThought();
        activeText = null;
        const card = buildApprovalCard(data, assistant);
        approvalCards.set(data.id, card);
        scrollToBottom(true);
      } else if (eventName === "approval_resolved") {
        const card = approvalCards.get(data.id);
        if (card) {
          for (const b of card.actions.querySelectorAll("button")) b.disabled = true;
          card.statusText.textContent = `Decision: ${data.decision}`;
        }
      } else if (eventName === "turn_usage") {
        assistant.stats.textContent = formatTurnStats(data);
        state.activeTelemetry.push(data);
        updateTopbarMetrics();
      } else if (eventName === "error") {
        const err = document.createElement("div");
        err.className = "message-error";
        err.textContent = data.message || "Unknown error";
        assistant.errorSlot.appendChild(err);
      } else if (eventName === "done") {
        if (data.conversation_id) {
          state.runtime = { ...(state.runtime || {}), conversation_id: data.conversation_id };
          els.renameThreadBtn.hidden = false;
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const block of blocks) {
        if (!block.trim() || block.startsWith(":")) continue;
        let eventName = "message";
        const dataLines = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (!dataLines.length) continue;
        try {
          handleEvent(eventName, JSON.parse(dataLines.join("\n")));
        } catch {
          // ignore malformed event chunk
        }
      }
    }

    finalizeActiveThought();
    if (allText) {
      appendMediaPreviews(assistant.mediaSlot, allText);
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      const errEl = document.createElement("div");
      errEl.className = "message-error";
      errEl.textContent = err.message;
      assistant.errorSlot.appendChild(errEl);
    }
  } finally {
    clearCursor();
    finalizeActiveThought();
    state.abortController = null;
    setStreaming(false);
    await loadThreads();
    if (state.runtime?.conversation_id) {
      const currentThread = state.threads.find((t) => t.conversation_id === state.runtime.conversation_id);
      if (currentThread) {
        state.activeThread = currentThread;
        els.activeThreadTitle.textContent = currentThread.title;
      }
    }
    if (state.drawerOpen && state.drawerTab === "stats") {
      loadStats();
    }
  }
}

async function cancelChat() {
  try {
    await apiJson("/api/chat/cancel", { method: "POST", body: "{}" });
  } catch {
    // ignore
  }
  state.abortController?.abort();
}

function makeKvItem(label, value) {
  const wrap = document.createElement("div");
  wrap.className = "kv-item";
  const l = document.createElement("span");
  l.className = "kv-label";
  l.textContent = label;
  const v = document.createElement("span");
  v.className = "kv-value";
  v.textContent = value;
  wrap.append(l, v);
  return wrap;
}

function makeProgressRow(label, valueText, pct) {
  const row = document.createElement("div");
  row.className = "progress-row";
  const lbl = document.createElement("div");
  lbl.className = "progress-label";
  const left = document.createElement("span");
  left.textContent = label;
  const right = document.createElement("span");
  right.textContent = valueText;
  lbl.append(left, right);
  const progress = document.createElement("progress");
  progress.className = "meter";
  progress.max = 100;
  progress.value = Math.min(100, Math.max(0, Number(pct || 0)));
  row.append(lbl, progress);
  return row;
}

async function loadStats() {
  const params = new URLSearchParams();
  if (state.statsFilterBackend) params.set("backend", state.statsFilterBackend);
  if (state.statsFilterModel) params.set("model", state.statsFilterModel);
  try {
    const data = await apiJson(`/api/stats${params.toString() ? `?${params}` : ""}`);
    const root = els.drawerStats;
    root.textContent = "";

    // Active context usage card
    const ctxCard = document.createElement("section");
    ctxCard.className = "panel-card";
    const ctxH = document.createElement("h3");
    ctxH.textContent = "Active Context";
    ctxCard.appendChild(ctxH);
    const rt = state.runtime || {};
    const lastRec = state.activeTelemetry[state.activeTelemetry.length - 1];
    const usedCtx = lastRec ? Number(lastRec.prompt_tokens || 0) : 0;
    const ctxMax = Number(rt.ctx_size || 0);
    const pct = ctxMax > 0 ? (usedCtx / ctxMax) * 100 : 0;
    ctxCard.appendChild(
      makeProgressRow(
        "Last prompt / ctx",
        ctxMax > 0 ? `${fmtInt(usedCtx)} / ${fmtInt(ctxMax)} (${pct.toFixed(1)}%)` : `${fmtInt(usedCtx)}`,
        pct,
      ),
    );
    if (rt.compaction_threshold) {
      const note = document.createElement("p");
      note.className = "muted-note mono";
      note.textContent = `compaction threshold: ${fmtInt(rt.compaction_threshold)} tok`;
      ctxCard.appendChild(note);
    }
    root.appendChild(ctxCard);

    // Totals card
    const totals = data.totals || {};
    const totalsCard = document.createElement("section");
    totalsCard.className = "panel-card";
    const totalsH = document.createElement("h3");
    totalsH.textContent = "Historical Totals";
    totalsCard.appendChild(totalsH);
    const grid = document.createElement("div");
    grid.className = "kv-grid";
    grid.append(
      makeKvItem("Turns", fmtInt(totals.turns)),
      makeKvItem("Cache Hit", `${Number(totals.cache_hit_pct || 0).toFixed(1)}%`),
      makeKvItem("Prompt Tokens", fmtInt(totals.prompt_tokens)),
      makeKvItem("Output Tokens", fmtInt(totals.candidates_tokens)),
      makeKvItem("Thoughts", fmtInt(totals.thoughts_tokens)),
      makeKvItem("Duration", `${Number(totals.duration_s || 0).toFixed(1)}s`),
    );
    totalsCard.appendChild(grid);
    root.appendChild(totalsCard);

    // Filters + by model card
    const modelsCard = document.createElement("section");
    modelsCard.className = "panel-card";
    const modelsH = document.createElement("h3");
    modelsH.textContent = "By Backend / Model";
    modelsCard.appendChild(modelsH);

    const filterRow = document.createElement("div");
    filterRow.className = "filter-row";
    const backendSel = document.createElement("select");
    backendSel.className = "select";
    for (const [val, label] of [["", "All backends"], ["openai", "openai"], ["litert", "litert"]]) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      if (val === state.statsFilterBackend) opt.selected = true;
      backendSel.appendChild(opt);
    }
    backendSel.addEventListener("change", () => {
      state.statsFilterBackend = backendSel.value;
      loadStats();
    });
    const modelInput = document.createElement("input");
    modelInput.type = "search";
    modelInput.className = "input";
    modelInput.placeholder = "Model filter...";
    modelInput.value = state.statsFilterModel;
    modelInput.addEventListener("change", () => {
      state.statsFilterModel = modelInput.value.trim();
      loadStats();
    });
    filterRow.append(backendSel, modelInput);
    modelsCard.appendChild(filterRow);

    const byModel = data.by_model || [];
    if (!byModel.length) {
      const p = document.createElement("p");
      p.className = "muted-note";
      p.textContent = "No matching telemetry records.";
      modelsCard.appendChild(p);
    } else {
      const maxTokens = Math.max(1, ...byModel.map((m) => Number(m.total_tokens || 0)));
      for (const m of byModel) {
        const item = document.createElement("div");
        item.className = "model-bar-item";
        const speed = m.decode_tps ? `decode ${m.decode_tps} t/s` : m.wall_tps ? `~${m.wall_tps} t/s wall` : "";
        item.appendChild(
          makeProgressRow(
            `[${m.backend}] ${m.model}`,
            `${fmtInt(m.total_tokens)} tok`,
            (Number(m.total_tokens || 0) / maxTokens) * 100,
          ),
        );
        const meta = document.createElement("div");
        meta.className = "model-bar-meta";
        meta.textContent = [
          `${m.turns}t`,
          `hit ${Number(m.cache_hit_pct || 0).toFixed(1)}%`,
          speed,
          m.avg_ttft_s ? `TTFT ${m.avg_ttft_s}s` : "",
        ].filter(Boolean).join(" · ");
        item.appendChild(meta);
        modelsCard.appendChild(item);
      }
    }
    root.appendChild(modelsCard);

    // Recent turns table
    const recent = data.recent || [];
    if (recent.length) {
      const recCard = document.createElement("section");
      recCard.className = "panel-card";
      const recH = document.createElement("h3");
      recH.textContent = "Recent Turns";
      recCard.appendChild(recH);
      const table = document.createElement("table");
      table.className = "stats-table";
      table.innerHTML =
        "<thead><tr><th>Model</th><th class=\"num\">In</th><th class=\"num\">Out</th><th class=\"num\">Time</th></tr></thead>";
      const tbody = document.createElement("tbody");
      for (const r of recent.slice(0, 12)) {
        const tr = document.createElement("tr");
        const mTd = document.createElement("td");
        mTd.textContent = r.model;
        const inTd = document.createElement("td");
        inTd.className = "num";
        inTd.textContent = fmtInt(r.prompt_tokens);
        const outTd = document.createElement("td");
        outTd.className = "num";
        outTd.textContent = fmtInt(r.candidates_tokens);
        const tTd = document.createElement("td");
        tTd.className = "num";
        tTd.textContent = `${Number(r.duration_s || 0).toFixed(1)}s`;
        tr.append(mTd, inTd, outTd, tTd);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      recCard.appendChild(table);
      root.appendChild(recCard);
    }

    if (data.telemetry_path) {
      const p = document.createElement("p");
      p.className = "muted-note mono";
      p.textContent = data.telemetry_path;
      root.appendChild(p);
    }
  } catch (err) {
    els.drawerStats.textContent = `Failed to load stats: ${err.message}`;
  }
}

function makeStatusRow(key, val) {
  const row = document.createElement("div");
  row.className = "status-row";
  const k = document.createElement("span");
  k.className = "status-key";
  k.textContent = key;
  const v = document.createElement("span");
  v.className = "status-val";
  v.textContent = val;
  row.append(k, v);
  return row;
}

async function loadStatus() {
  try {
    const st = await apiJson("/api/status");
    const root = els.drawerStatus;
    root.textContent = "";

    const genCard = document.createElement("section");
    genCard.className = "panel-card";
    const genH = document.createElement("h3");
    genH.textContent = `zerog ${st.version || ""}`;
    genCard.appendChild(genH);
    genCard.append(
      makeStatusRow("Config", `${st.config?.path || ""} (${st.config?.exists ? "loaded" : "defaults"})`),
      makeStatusRow("HF_HOME", st.hf_home ? `${st.hf_home} [${st.hf_home_source}]` : "(unset)"),
      makeStatusRow("ZEROG_MODELS_HOME", st.models_home ? `${st.models_home} [${st.models_home_source}]` : "(unset)"),
    );
    for (const w of st.config?.warnings || []) {
      const warn = document.createElement("div");
      warn.className = "status-warn";
      warn.textContent = `Warning: ${w}`;
      genCard.appendChild(warn);
    }
    root.appendChild(genCard);

    const backendsCard = document.createElement("section");
    backendsCard.className = "panel-card";
    const backendsH = document.createElement("h3");
    backendsH.textContent = "Backends";
    backendsCard.appendChild(backendsH);
    for (const b of st.backends || []) {
      let summary = "not installed";
      if (b.installed) {
        const flavor = b.inferred_flavor ? ` (${b.inferred_flavor})` : "";
        summary = `${b.inferred_version || "installed"}${flavor}`;
      }
      if (b.server_reachable === true) {
        const loaded = (b.loaded_models || []).join(", ") || "none";
        summary += ` · online (loaded: ${loaded})`;
      } else if (b.server_reachable === false) {
        summary += " · offline";
      }
      backendsCard.appendChild(makeStatusRow(b.name, summary));
    }
    root.appendChild(backendsCard);

    const modelsDirCard = document.createElement("section");
    modelsDirCard.className = "panel-card";
    const mdH = document.createElement("h3");
    mdH.textContent = "Model Directories";
    modelsDirCard.appendChild(mdH);
    for (const md of st.model_dirs || []) {
      modelsDirCard.appendChild(makeStatusRow(md.kind, `${md.path} [${md.exists ? "ok" : "missing"}]`));
    }
    root.appendChild(modelsDirCard);

    const toolsCard = document.createElement("section");
    toolsCard.className = "panel-card";
    const toolsH = document.createElement("h3");
    toolsH.textContent = "Tools";
    toolsCard.appendChild(toolsH);
    toolsCard.append(
      makeStatusRow("search", st.search_status || ""),
      makeStatusRow("image", st.image_status || ""),
      makeStatusRow("mesh3d", st.mesh3d_status || ""),
      makeStatusRow("audio", st.audio_status || ""),
    );
    root.appendChild(toolsCard);
  } catch (err) {
    els.drawerStatus.textContent = `Failed to load status: ${err.message}`;
  }
}

function openDrawer(tab) {
  if (state.drawerOpen && state.drawerTab === tab) {
    closeDrawer();
    return;
  }
  state.drawerOpen = true;
  state.drawerTab = tab;
  els.drawer.hidden = false;
  els.tabStats.classList.toggle("active", tab === "stats");
  els.tabStats.setAttribute("aria-selected", String(tab === "stats"));
  els.tabStatus.classList.toggle("active", tab === "status");
  els.tabStatus.setAttribute("aria-selected", String(tab === "status"));
  els.drawerStats.hidden = tab !== "stats";
  els.drawerStatus.hidden = tab !== "status";
  els.toggleStatsBtn.setAttribute("aria-pressed", String(tab === "stats"));
  els.toggleStatusBtn.setAttribute("aria-pressed", String(tab === "status"));
  if (tab === "stats") loadStats();
  else loadStatus();
}

function closeDrawer() {
  state.drawerOpen = false;
  els.drawer.hidden = true;
  els.toggleStatsBtn.setAttribute("aria-pressed", "false");
  els.toggleStatusBtn.setAttribute("aria-pressed", "false");
}

function autoResizePrompt() {
  els.promptInput.style.height = "auto";
  els.promptInput.style.height = `${Math.min(els.promptInput.scrollHeight, 220)}px`;
}

function bindEvents() {
  els.toggleSidebarBtn.addEventListener("click", () => {
    setSidebarCollapsed(!els.app.classList.contains("sidebar-collapsed"));
  });
  els.themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme;
    setTheme(current === "dark" ? "light" : "dark");
  });
  els.newChatBtn.addEventListener("click", startNewChat);
  els.renameThreadBtn.addEventListener("click", renameActiveThread);
  els.threadSearch.addEventListener("input", () => loadThreads());

  els.toggleStatsBtn.addEventListener("click", () => openDrawer("stats"));
  els.sidebarStatsBtn.addEventListener("click", () => openDrawer("stats"));
  els.emptyStatsBtn.addEventListener("click", () => openDrawer("stats"));
  els.toggleStatusBtn.addEventListener("click", () => openDrawer("status"));
  els.emptyStatusBtn.addEventListener("click", () => openDrawer("status"));
  els.tabStats.addEventListener("click", () => openDrawer("stats"));
  els.tabStatus.addEventListener("click", () => openDrawer("status"));
  els.drawerCloseBtn.addEventListener("click", closeDrawer);
  els.drawerRefreshBtn.addEventListener("click", () => {
    if (state.drawerTab === "stats") loadStats();
    else loadStatus();
  });

  els.modelSelect.addEventListener("change", async () => {
    const selected = els.modelSelect.value;
    if (!selected) return;
    try {
      const updated = await apiJson("/api/settings", {
        method: "POST",
        body: JSON.stringify({ model: selected }),
      });
      state.activeThread = null;
      state.activeTelemetry = [];
      applyRuntimeState(updated);
      renderMessages([], []);
      renderThreadList();
      showToast(`Switched model to ${updated.model}`);
    } catch (err) {
      showToast(`Model switch failed: ${err.message}`);
      loadModels();
    }
  });

  els.modePill.addEventListener("click", async () => {
    const nextMode = state.runtime?.mode === "auto" ? "ask" : "auto";
    try {
      const updated = await apiJson("/api/settings", {
        method: "POST",
        body: JSON.stringify({ mode: nextMode }),
      });
      applyRuntimeState(updated);
    } catch (err) {
      showToast(`Mode switch failed: ${err.message}`);
    }
  });

  els.thoughtsToggle.addEventListener("change", async () => {
    try {
      const updated = await apiJson("/api/settings", {
        method: "POST",
        body: JSON.stringify({ show_thoughts: els.thoughtsToggle.checked }),
      });
      applyRuntimeState(updated);
    } catch (err) {
      showToast(`Failed to update thoughts setting: ${err.message}`);
    }
  });

  els.attachBtn.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files?.length) {
      uploadFiles(els.fileInput.files);
      els.fileInput.value = "";
    }
  });

  // Drag & drop attachment upload
  const composerWrap = els.promptInput.closest(".composer-wrap");
  if (composerWrap) {
    composerWrap.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropOverlay.hidden = false;
    });
    composerWrap.addEventListener("dragleave", (e) => {
      if (!composerWrap.contains(e.relatedTarget)) {
        els.dropOverlay.hidden = true;
      }
    });
    composerWrap.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropOverlay.hidden = true;
      if (e.dataTransfer?.files?.length) {
        uploadFiles(e.dataTransfer.files);
      }
    });
  }

  els.promptInput.addEventListener("input", autoResizePrompt);
  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });
  els.sendBtn.addEventListener("click", sendPrompt);
  els.stopBtn.addEventListener("click", cancelChat);

  // Event delegation for code block Copy buttons
  els.chatMessages.addEventListener("click", async (e) => {
    const btn = e.target.closest(".copy-code-btn");
    if (!btn) return;
    const code = btn.closest(".code-block")?.querySelector("pre code")?.textContent || "";
    try {
      await navigator.clipboard.writeText(code);
      const orig = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => {
        btn.textContent = orig;
      }, 1400);
    } catch {
      showToast("Clipboard permission denied.");
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (state.drawerOpen) closeDrawer();
    }
  });
}

async function bootstrap() {
  initTheme();
  initSidebar();
  bindEvents();
  try {
    const rt = await apiJson("/api/state");
    applyRuntimeState(rt);
    await Promise.all([loadModels(), loadThreads()]);
    if (rt.conversation_id) {
      await openThread(rt.conversation_id);
    }
  } catch (err) {
    showToast(`Startup error: ${err.message}`);
  }
}

bootstrap();
