/* LocalMesh — 100% Offline Vanilla ES6 Frontend */
"use strict";

const state = {
  conversationId: null,
  mode: "study_rag",
  networkMode: "fast",
  selectedSubjects: new Set(),
  attachedImages: [],
  installedModels: [],
  abortController: null,
  activeRequestId: null,
  citationsByMsg: new Map(),
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function showToast(msg, ms = 2600) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), ms);
}

/* Lightweight offline Markdown renderer (headings, tables, lists, code, details, citations) */
function renderMarkdown(raw, msgId) {
  const blocks = [];
  let text = String(raw || "").replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(`<pre><code>${escapeHtml(code.trimEnd())}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  // Preserve safe <details><summary>...</summary>...</details> for MCQ drill
  const detailsBlocks = [];
  text = text.replace(/<details>\s*<summary>([\s\S]*?)<\/summary>([\s\S]*?)<\/details>/gi, (_, sum, body) => {
    const idx = detailsBlocks.length;
    detailsBlocks.push(`<details><summary>${escapeHtml(sum.trim())}</summary><div class="md-sub">${renderInlineLines(body.trim(), msgId)}</div></details>`);
    return `@@DETAIL_${idx}@@`;
  });

  let html = renderInlineLines(text, msgId);
  html = html.replace(/@@CODEBLOCK_(\d+)@@/g, (_, i) => blocks[Number(i)] || "");
  html = html.replace(/@@DETAIL_(\d+)@@/g, (_, i) => detailsBlocks[Number(i)] || "");
  return html;
}

function formatInline(str, msgId) {
  let out = escapeHtml(str);
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  // Clickable [filename.pdf, p. X] citation badges
  out = out.replace(/\[([^\]\n]+?,\s*p\.\s*\d+)\]/g, (full, inner) => {
    return `<button class="cite-chip" data-msg="${escapeHtml(msgId)}" data-cite="${escapeHtml(inner)}">${escapeHtml(full)}</button>`;
  });
  return out;
}

function renderInlineLines(text, msgId) {
  const lines = text.split(/\r?\n/);
  const out = [];
  let inList = null;
  let tableRows = [];

  const flushList = () => { if (inList) { out.push(`</${inList}>`); inList = null; } };
  const flushTable = () => {
    if (!tableRows.length) return;
    const rows = tableRows.filter((r) => !/^\|[\s:\-|]+\|$/.test(r.trim()));
    const htmlRows = rows.map((r, idx) => {
      const cells = r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const tag = idx === 0 ? "th" : "td";
      return `<tr>${cells.map((c) => `<${tag}>${formatInline(c, msgId)}</${tag}>`).join("")}</tr>`;
    }).join("");
    out.push(`<table>${htmlRows}</table>`);
    tableRows = [];
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (/^@@(CODEBLOCK|DETAIL)_\d+@@$/.test(trimmed)) { flushList(); flushTable(); out.push(trimmed); continue; }
    if (trimmed.startsWith("|") && trimmed.endsWith("|")) { flushList(); tableRows.push(trimmed); continue; }
    flushTable();
    if (!trimmed) { flushList(); continue; }
    const h = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (h) { flushList(); out.push(`<h${h[1].length}>${formatInline(h[2], msgId)}</h${h[1].length}>`); continue; }
    if (trimmed.startsWith("> ")) { flushList(); out.push(`<blockquote>${formatInline(trimmed.slice(2), msgId)}</blockquote>`); continue; }
    const ul = trimmed.match(/^[-*]\s+(.+)$/);
    if (ul) {
      if (inList !== "ul") { flushList(); out.push("<ul>"); inList = "ul"; }
      out.push(`<li>${formatInline(ul[1], msgId)}</li>`);
      continue;
    }
    const ol = trimmed.match(/^\d+\.\s+(.+)$/);
    if (ol) {
      if (inList !== "ol") { flushList(); out.push("<ol>"); inList = "ol"; }
      out.push(`<li>${formatInline(ol[1], msgId)}</li>`);
      continue;
    }
    flushList();
    out.push(`<p>${formatInline(trimmed, msgId)}</p>`);
  }
  flushList();
  flushTable();
  return out.join("");
}

/* API Helpers */
async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json();
}

async function refreshHealth() {
  try {
    const data = await api("/api/health");
    const online = data.ollama?.ok;
    const dot = $("statusBadge").querySelector(".dot");
    dot.className = `dot ${online ? "online" : "offline"}`;
    state.installedModels = data.ollama?.models || [];
    $("statusText").textContent = online ? `${state.installedModels.length} models` : "Ollama offline";
    const rm = data.resolved_models || {};
    $("nodeEmbed").textContent = rm.embedder || "all-minilm";
    $("nodeRouter").textContent = rm.router || "gemma3:1b";
    $("nodeDrafter").textContent = rm.drafter || "qwen3.5:2b";
    $("nodeCritic").textContent = rm.critic || "phi4-mini";

    const banner = $("warningBanner");
    if (data.warnings?.length) {
      banner.textContent = data.warnings.join(" • ");
      banner.classList.remove("hidden");
    } else if (!online) {
      banner.textContent = `Ollama not reachable at ${data.ollama?.url || "127.0.0.1:11434"}. Start Ollama and run setup_models.bat.`;
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }
  } catch (e) {
    $("statusText").textContent = "Backend error";
  }
}

async function loadSettings() {
  const s = await api("/api/settings");
  document.documentElement.dataset.theme = s.theme || "dark";
  state.networkMode = s.network_mode || "fast";
  document.querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b.dataset.net === state.networkMode));
  $("setOllamaUrl").value = s.ollama_url;
  $("setTopK").value = s.rag_top_k;
  $("topKVal").textContent = s.rag_top_k;
  $("setCtx").value = String(s.num_ctx);
  $("setTheme").value = s.theme;
  populateModelSelects(s.models);
}

function populateModelSelects(modelsCfg) {
  const mapping = [["setEmbedder", "embedder"], ["setRouter", "router"], ["setDrafter", "drafter"], ["setCritic", "critic"]];
  for (const [id, role] of mapping) {
    const sel = $(id);
    const current = modelsCfg[role];
    const choices = Array.from(new Set([current, ...state.installedModels])).filter(Boolean);
    sel.innerHTML = choices.map((m) => `<option value="${escapeHtml(m)}" ${m === current ? "selected" : ""}>${escapeHtml(m)}</option>`).join("");
  }
}

async function loadHistory(query = "") {
  const data = await api(`/api/conversations?q=${encodeURIComponent(query)}`);
  const list = $("historyList");
  if (!data.conversations.length) {
    list.innerHTML = `<div class="muted-xs" style="padding:6px">No saved chats yet.</div>`;
    return;
  }
  list.innerHTML = data.conversations.map((c) => `
    <div class="history-item ${c.id === state.conversationId ? "active" : ""}" data-cid="${escapeHtml(c.id)}">
      <span class="history-title">${escapeHtml(c.title)}</span>
      <button class="history-del" data-del="${escapeHtml(c.id)}" title="Delete">×</button>
    </div>`).join("");
}

async function openConversation(cid) {
  const data = await api(`/api/conversations/${encodeURIComponent(cid)}`);
  state.conversationId = cid;
  clearFeed(false);
  for (const m of data.messages) {
    if (m.role === "user") appendUserMessage(m.content);
    else appendAssistantMessage(m.content, m.citations || [], m.trace || [], m.id);
  }
  await loadHistory($("historySearch").value);
}

async function loadKnowledge() {
  const data = await api("/api/knowledge");
  $("kbStats").textContent = `${data.stats.files} files · ${data.stats.chunks} chunks`;
  const list = $("subjectList");
  if (!data.subjects.length) {
    list.innerHTML = `<div class="muted-xs" style="padding:4px 2px">Drop PDFs/notes below &amp; click Re-index.</div>`;
    return;
  }
  list.innerHTML = data.subjects.map((s) => {
    const checked = state.selectedSubjects.has(s.subject) ? "checked" : "";
    return `<label class="subject-row"><input type="checkbox" value="${escapeHtml(s.subject)}" ${checked}/><span>${escapeHtml(s.subject)}</span><small>${s.files}f · ${s.chunks}c</small></label>`;
  }).join("");
}

/* Chat Rendering */
function clearFeed(showEmpty = true) {
  const feed = $("chatFeed");
  feed.querySelectorAll(".msg").forEach((el) => el.remove());
  $("emptyState").classList.toggle("hidden", !showEmpty);
}

function appendUserMessage(text) {
  $("emptyState").classList.add("hidden");
  const el = document.createElement("div");
  el.className = "msg user";
  el.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
  $("chatFeed").appendChild(el);
  scrollFeed();
}

function buildTraceHtml(trace, label = "Agent Network") {
  if (!trace || !trace.length) return `<summary class="trace-summary">⚡ ${escapeHtml(label)}</summary>`;
  const summary = trace.map((t) => `${t.node}${t.detail ? ` (${t.detail})` : ""}`).join(" → ");
  const items = trace.map((t) => `<div class="trace-step"><strong>${escapeHtml(t.node)}</strong> <span>${escapeHtml(t.model)} · ${escapeHtml(t.device || "")} · ${escapeHtml(t.detail || "")}</span></div>`).join("");
  return `<summary class="trace-summary">⚡ ${escapeHtml(summary)}</summary><div class="trace-list">${items}</div>`;
}

function appendAssistantMessage(content, citations = [], trace = [], msgId = `m_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`) {
  $("emptyState").classList.add("hidden");
  state.citationsByMsg.set(msgId, citations);
  const el = document.createElement("div");
  el.className = "msg assistant";
  el.dataset.msgid = msgId;
  el.innerHTML = `
    <details class="trace-details">${buildTraceHtml(trace)}</details>
    <div class="msg-bubble md">${renderMarkdown(content, msgId)}</div>
    <div class="msg-actions">
      <button class="btn btn-ghost btn-xs" data-act="save">Save to Notes (.md)</button>
      <button class="btn btn-ghost btn-xs" data-act="anki">Export Anki CSV</button>
      <button class="btn btn-ghost btn-xs" data-act="copy">Copy</button>
    </div>`;
  el._rawContent = content;
  $("chatFeed").appendChild(el);
  scrollFeed();
  return el;
}

function scrollFeed() {
  const feed = $("chatFeed");
  feed.scrollTop = feed.scrollHeight;
}

/* Streaming Send */
async function sendMessage(overrideText = null) {
  const text = (overrideText ?? $("promptInput").value).trim();
  if (!text || state.abortController) return;
  $("promptInput").value = "";
  autoGrow();
  appendUserMessage(text);

  const images = state.attachedImages.map((i) => i.base64);
  state.attachedImages = [];
  renderAttachments();

  const requestId = `req_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const msgId = `live_${requestId}`;
  state.activeRequestId = requestId;
  state.abortController = new AbortController();
  $("sendBtn").classList.add("hidden");
  $("stopBtn").classList.remove("hidden");

  const msgEl = appendAssistantMessage("", [], [], msgId);
  const traceEl = msgEl.querySelector(".trace-details");
  const bubbleEl = msgEl.querySelector(".msg-bubble");
  bubbleEl.innerHTML = `<span class="muted-xs">Routing through local network…</span>`;
  let acc = "";
  let citations = [];
  let trace = [];

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify({
        request_id: requestId, conversation_id: state.conversationId,
        message: text, mode: state.mode, network_mode: state.networkMode,
        subjects: Array.from(state.selectedSubjects), images,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const block of parts) {
        const lines = block.split("\n");
        const ev = (lines.find((l) => l.startsWith("event:")) || "").slice(6).trim();
        const dataRaw = lines.filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("");
        if (!ev || !dataRaw) continue;
        const data = JSON.parse(dataRaw);
        if (ev === "meta") { state.conversationId = data.conversation_id; }
        else if (ev === "stage") {
          if (data.trace) trace = data.trace;
          traceEl.innerHTML = buildTraceHtml(trace, data.label || "Working…");
        } else if (ev === "citations") {
          citations = data.citations || [];
          state.citationsByMsg.set(msgId, citations);
        } else if (ev === "token") {
          acc += data.text || "";
          bubbleEl.innerHTML = renderMarkdown(acc, msgId);
          scrollFeed();
        } else if (ev === "approval_required") {
          renderApprovalCard(msgEl, data);
        } else if (ev === "done") {
          acc = data.content || acc;
          citations = data.citations || citations;
          trace = data.trace || trace;
          state.citationsByMsg.set(msgId, citations);
          traceEl.innerHTML = buildTraceHtml(trace);
          bubbleEl.innerHTML = renderMarkdown(acc, msgId);
          msgEl._rawContent = acc;
        } else if (ev === "error") {
          bubbleEl.innerHTML = `<span style="color:var(--danger)">${escapeHtml(data.message)}</span>`;
        }
      }
    }
    await loadHistory($("historySearch").value);
  } catch (err) {
    if (err.name === "AbortError") {
      bubbleEl.innerHTML = renderMarkdown(acc || "_Generation stopped._", msgId);
    } else {
      bubbleEl.innerHTML = `<span style="color:var(--danger)">${escapeHtml(err.message)}</span>`;
    }
  } finally {
    state.abortController = null;
    state.activeRequestId = null;
    $("stopBtn").classList.add("hidden");
    $("sendBtn").classList.remove("hidden");
  }
}

function renderApprovalCard(msgEl, data) {
  const card = document.createElement("div");
  card.className = "approval-card";
  card.innerHTML = `
    <div class="approval-head">Approval Required: ${escapeHtml(data.action)} → ${escapeHtml(data.target_path)}</div>
    <pre class="approval-preview">${escapeHtml(data.preview || "")}</pre>
    <div class="approval-btns">
      <button class="btn btn-primary btn-xs" data-dec="true">Approve &amp; Run</button>
      <button class="btn btn-danger btn-xs" data-dec="false">Reject</button>
    </div>`;
  card.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const approved = btn.dataset.dec === "true";
      await api(`/api/approvals/${encodeURIComponent(data.approval_id)}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved }),
      });
      card.querySelector(".approval-btns").innerHTML = `<span class="muted-xs">${approved ? "✓ Approved" : "✕ Rejected"}</span>`;
    });
  });
  msgEl.insertBefore(card, msgEl.querySelector(".msg-actions"));
  scrollFeed();
}

function renderAttachments() {
  const bar = $("attachmentBar");
  if (!state.attachedImages.length) { bar.classList.add("hidden"); bar.innerHTML = ""; return; }
  bar.classList.remove("hidden");
  bar.innerHTML = state.attachedImages.map((img, i) => `
    <div class="thumb"><img src="${img.dataUrl}" alt="attachment" /><button data-rm="${i}">×</button></div>`).join("");
}

function autoGrow() {
  const ta = $("promptInput");
  ta.style.height = "auto";
  ta.style.height = Math.min(ta.scrollHeight, 150) + "px";
}

async function uploadFiles(files) {
  const subject = $("uploadSubject").value.trim() || "General";
  let count = 0;
  for (const file of files) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("subject", subject);
    try {
      await api("/api/knowledge/upload", { method: "POST", body: fd });
      count++;
    } catch (e) {
      showToast(`Upload failed: ${e.message}`, 3500);
    }
  }
  if (count) {
    showToast(`Uploaded ${count} file(s) to ${subject}. Click Re-index to embed.`);
    await loadKnowledge();
  }
}

/* Event Bindings */
function bindEvents() {
  $("newChatBtn").addEventListener("click", () => { state.conversationId = null; clearFeed(true); loadHistory(); });
  $("historySearch").addEventListener("input", (e) => loadHistory(e.target.value));
  $("historyList").addEventListener("click", async (e) => {
    const delId = e.target.dataset.del;
    if (delId) {
      e.stopPropagation();
      await api(`/api/conversations/${encodeURIComponent(delId)}`, { method: "DELETE" });
      if (state.conversationId === delId) { state.conversationId = null; clearFeed(true); }
      return loadHistory($("historySearch").value);
    }
    const item = e.target.closest(".history-item");
    if (item) openConversation(item.dataset.cid);
  });

  $("subjectList").addEventListener("change", (e) => {
    if (e.target.type !== "checkbox") return;
    if (e.target.checked) state.selectedSubjects.add(e.target.value);
    else state.selectedSubjects.delete(e.target.value);
  });

  $("reindexBtn").addEventListener("click", async () => {
    const btn = $("reindexBtn");
    btn.disabled = true; btn.textContent = "Indexing…";
    try {
      const res = await api("/api/knowledge/reindex", { method: "POST" });
      showToast(`Indexed ${res.stats.indexed}, skipped ${res.stats.skipped}, pruned ${res.stats.pruned}.`);
      await loadKnowledge(); await refreshHealth();
    } catch (e) { showToast(e.message, 4000); }
    finally { btn.disabled = false; btn.textContent = "Re-index"; }
  });

  const dz = $("dropZone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("dragover"); uploadFiles(e.dataTransfer.files); });
  $("fileInput").addEventListener("change", (e) => { uploadFiles(e.target.files); e.target.value = ""; });

  document.querySelectorAll(".pill").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".pill").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.mode = b.dataset.mode;
  }));
  document.querySelectorAll(".seg").forEach((b) => b.addEventListener("click", async () => {
    document.querySelectorAll(".seg").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.networkMode = b.dataset.net;
    await api("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ network_mode: state.networkMode }) });
  }));
  document.querySelectorAll(".starter-chip").forEach((c) => c.addEventListener("click", () => sendMessage(c.dataset.prompt)));

  $("sendBtn").addEventListener("click", () => sendMessage());
  $("stopBtn").addEventListener("click", async () => {
    if (state.activeRequestId) fetch(`/api/chat/stop/${encodeURIComponent(state.activeRequestId)}`, { method: "POST" }).catch(() => {});
    if (state.abortController) state.abortController.abort();
  });
  $("promptInput").addEventListener("input", autoGrow);
  $("promptInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });

  $("imageInput").addEventListener("change", (e) => {
    for (const file of e.target.files) {
      const reader = new FileReader();
      reader.onload = () => {
        const dataUrl = String(reader.result);
        state.attachedImages.push({ dataUrl, base64: dataUrl.split(",")[1] });
        renderAttachments();
      };
      reader.readAsDataURL(file);
    }
    e.target.value = "";
  });
  $("attachmentBar").addEventListener("click", (e) => {
    if (e.target.dataset.rm !== undefined) {
      state.attachedImages.splice(Number(e.target.dataset.rm), 1);
      renderAttachments();
    }
  });

  $("chatFeed").addEventListener("click", async (e) => {
    const chip = e.target.closest(".cite-chip");
    if (chip) {
      const list = state.citationsByMsg.get(chip.dataset.msg) || [];
      const key = `[${chip.dataset.cite}]`.toLowerCase();
      const match = list.find((c) => c.citation.toLowerCase() === key) || list.find((c) => chip.dataset.cite.toLowerCase().includes(c.filename.toLowerCase()));
      if (match) {
        $("popTitle").textContent = match.citation;
        $("popMeta").textContent = `Subject: ${match.subject} · Similarity: ${match.score}`;
        $("popText").textContent = match.text;
        $("citationPopover").classList.remove("hidden");
      }
      return;
    }
    const actBtn = e.target.closest("[data-act]");
    if (!actBtn) return;
    const msgEl = actBtn.closest(".msg");
    const content = msgEl._rawContent || "";
    const act = actBtn.dataset.act;
    if (act === "copy") { await navigator.clipboard.writeText(content); showToast("Copied to clipboard"); }
    else if (act === "save") {
      const res = await api("/api/notes/save", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: `note_${Date.now()}.md`, content, subject: Array.from(state.selectedSubjects)[0] || "General" }),
      });
      showToast(`Saved to workspace/${res.path}`);
    } else if (act === "anki") {
      const res = await api("/api/notes/export-anki", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: `anki_${Date.now()}.csv`, content, tag: Array.from(state.selectedSubjects)[0] || "LocalMesh" }),
      });
      showToast(`Exported ${res.count} Anki card(s) to workspace/${res.path}`);
    }
  });

  $("popClose").addEventListener("click", () => $("citationPopover").classList.add("hidden"));
  $("settingsBtn").addEventListener("click", () => $("settingsModal").classList.remove("hidden"));
  $("statusBadge").addEventListener("click", refreshHealth);
  $("closeSettingsBtn").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
  $("cancelSettingsBtn").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
  $("setTopK").addEventListener("input", (e) => ($("topKVal").textContent = e.target.value));
  $("checkOllamaBtn").addEventListener("click", async () => {
    $("ollamaCheckMsg").textContent = "Testing…";
    try {
      await api("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ollama_url: $("setOllamaUrl").value }) });
      await refreshHealth();
      const s = await api("/api/settings");
      populateModelSelects(s.models);
      $("ollamaCheckMsg").textContent = state.installedModels.length ? `Connected (${state.installedModels.length} models)` : "Connected, no models pulled yet";
    } catch (e) { $("ollamaCheckMsg").textContent = e.message; }
  });
  $("saveSettingsBtn").addEventListener("click", async () => {
    try {
      const updated = await api("/api/settings", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ollama_url: $("setOllamaUrl").value,
          models: { embedder: $("setEmbedder").value, router: $("setRouter").value, drafter: $("setDrafter").value, critic: $("setCritic").value },
          rag_top_k: Number($("setTopK").value),
          num_ctx: Number($("setCtx").value),
          theme: $("setTheme").value,
        }),
      });
      document.documentElement.dataset.theme = updated.theme;
      $("settingsModal").classList.add("hidden");
      showToast("Settings saved");
      await refreshHealth();
    } catch (e) { showToast(e.message, 4000); }
  });

  // Zero-copy Downloads Picker
  $("openDownloadsBtn").addEventListener("click", openDownloadsModal);
  $("closeDownloadsBtn").addEventListener("click", () => $("downloadsModal").classList.add("hidden"));
  $("cancelDownloadsBtn").addEventListener("click", () => $("downloadsModal").classList.add("hidden"));
  $("dlSearch").addEventListener("input", (e) => loadDownloads(e.target.value));
  $("dlFileList").addEventListener("change", updateDlCount);
  $("linkSelectedBtn").addEventListener("click", linkSelectedDownloads);
  $("linkedList").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-unlink]");
    if (!btn) return;
    await api("/api/knowledge/unlink", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path: btn.dataset.unlink }) });
    showToast("Unlinked from index (original kept in Downloads).");
    await loadLinks();
    try { await api("/api/knowledge/reindex", { method: "POST" }); await loadKnowledge(); } catch (_) {}
  });
}

function fmtSize(bytes) {
  if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

async function loadLinks() {
  const data = await api("/api/knowledge/links");
  const el = $("linkedList");
  if (!data.links.length) { el.innerHTML = ""; return; }
  el.innerHTML = data.links.map((l) => `
    <div class="linked-item" title="${escapeHtml(l.path)}">
      <span class="linked-name">${escapeHtml(l.filename)}</span>
      <span class="linked-tag">${escapeHtml(l.subject)}</span>
      ${l.exists ? "" : `<span class="linked-miss">missing</span>`}
      <button class="unlink-btn" data-unlink="${escapeHtml(l.path)}" title="Unlink (keeps original file)">×</button>
    </div>`).join("");
}

function updateDlCount() {
  const n = $("dlFileList").querySelectorAll("input[type='checkbox']:checked").length;
  $("dlSelectedCount").textContent = `${n} selected`;
}

async function loadDownloads(q = "") {
  const list = $("dlFileList");
  list.innerHTML = `<div class="muted-xs" style="padding:10px">Scanning Downloads…</div>`;
  try {
    const data = await api(`/api/downloads?q=${encodeURIComponent(q)}`);
    if (!data.files.length) {
      list.innerHTML = `<div class="muted-xs" style="padding:10px">No PDF, MD, or TXT files found in ${escapeHtml(data.folder)}.</div>`;
      updateDlCount();
      return;
    }
    list.innerHTML = data.files.map((f) => `
      <label class="dl-row">
        <input type="checkbox" value="${escapeHtml(f.relative_path)}" />
        <div class="dl-info">
          <div class="dl-name">${escapeHtml(f.filename)}</div>
          <div class="dl-meta">${escapeHtml(f.relative_path)} · ${fmtSize(f.size)}</div>
        </div>
        ${f.linked ? `<span class="dl-badge">${escapeHtml(f.subject || "Linked")}</span>` : ""}
      </label>`).join("");
    updateDlCount();
  } catch (e) {
    list.innerHTML = `<div class="muted-xs" style="padding:10px;color:var(--danger)">${escapeHtml(e.message)}</div>`;
  }
}

async function openDownloadsModal() {
  $("dlSearch").value = "";
  $("downloadsModal").classList.remove("hidden");
  await loadDownloads("");
}

async function linkSelectedDownloads() {
  const checks = Array.from($("dlFileList").querySelectorAll("input[type='checkbox']:checked"));
  if (!checks.length) return showToast("Check at least one file first.");
  const btn = $("linkSelectedBtn");
  btn.disabled = true; btn.textContent = "Linking & Indexing…";
  try {
    const subject = $("dlSubject").value.trim() || "General";
    await api("/api/knowledge/link", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ relative_paths: checks.map((c) => c.value), subject }),
    });
    const r = await api("/api/knowledge/reindex", { method: "POST" });
    $("downloadsModal").classList.add("hidden");
    showToast(`Linked ${checks.length} file(s) zero-copy! Indexed ${r.stats.indexed}, skipped ${r.stats.skipped}.`);
    await Promise.all([loadLinks(), loadKnowledge(), refreshHealth()]);
  } catch (e) {
    showToast(e.message, 4000);
  } finally {
    btn.disabled = false; btn.textContent = "Link & Index Selected";
  }
}

(async function init() {
  bindEvents();
  await refreshHealth();
  await loadSettings();
  await Promise.all([loadHistory(), loadKnowledge(), loadLinks()]);
})();
