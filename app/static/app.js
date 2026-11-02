import { renderLatency, renderSources, renderBadges, escapeHtml } from "./result.js";

const state = {
  preset: "balanced",
  presets: [],
};

const $ = (id) => document.getElementById(id);

async function loadConfig() {
  const [configRes, healthRes] = await Promise.all([
    fetch("/api/config"),
    fetch("/api/health"),
  ]);
  const config = await configRes.json();
  const health = await healthRes.json();

  state.presets = config.presets;
  state.preset = config.default_preset || "balanced";

  renderTrianglePoints();
  updatePresetDetail();

  const status = $("indexStatus");
  const ready = health.index_ready;
  status.innerHTML = `
    <li><span>Unified index</span><span class="${ready ? "dot-ok" : "dot-bad"}">${ready ? "ready" : "missing"}</span></li>
  `;
}

function renderTrianglePoints() {
  const root = $("trianglePoints");
  root.innerHTML = "";
  state.presets.forEach((p) => {
    const tri = p.triangle || {};
    const x = (tri.x ?? 0.5) * 100;
    const y = (tri.y ?? 0.5) * 100;
    const role = tri.role || "vertex";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `triangle-point triangle-point-${role}` + (p.id === state.preset ? " selected" : "");
    btn.dataset.preset = p.id;
    btn.style.left = `${x}%`;
    btn.style.top = `${y}%`;
    btn.title = p.retrieval_summary;
    btn.setAttribute("aria-label", `${p.label}: ${p.retrieval_summary}`);
    btn.innerHTML = `<span class="point-label">${escapeHtml(p.label)}</span>`;
    btn.addEventListener("click", () => selectPreset(p.id));
    root.appendChild(btn);
  });
}

function selectPreset(id) {
  state.preset = id;
  document.querySelectorAll(".triangle-point").forEach((el) => {
    el.classList.toggle("selected", el.dataset.preset === id);
  });
  updatePresetDetail();
}

function buildDetailLines(p) {
  if (Array.isArray(p.detail_lines) && p.detail_lines.length) {
    return p.detail_lines;
  }
  if (p.retrieval_k != null && p.top_k != null) {
    const lines = [];
    if (p.retrieval_k === p.top_k) {
      lines.push(`k = ${p.top_k}`);
    } else {
      lines.push(`retrieve ${p.retrieval_k} → top-k ${p.top_k}`);
    }
    lines.push(`rerank: ${p.rerank || "none"}`);
    const privacyLabels = {
      off: "가명화 없음",
      redaction: "Redaction",
      vault: "Vault",
      fpe: "FPE",
    };
    lines.push(`가명화: ${privacyLabels[p.privacy_mode] || p.privacy_mode || "—"}`);
    return lines;
  }
  if (p.retrieval_summary) {
    return p.retrieval_summary.split(" · ").map((s) => s.trim()).filter(Boolean);
  }
  return [];
}

function updatePresetDetail() {
  const p = state.presets.find((x) => x.id === state.preset);
  const root = $("presetMeta");
  if (!root) return;
  if (!p) {
    root.innerHTML = `<div class="preset-detail-line">프리셋 정보를 불러올 수 없습니다.</div>`;
    return;
  }
  const lines = buildDetailLines(p);
  if (!lines.length) {
    root.innerHTML = `<div class="preset-detail-line">${escapeHtml(p.retrieval_summary || p.label || "—")}</div>`;
    return;
  }
  root.innerHTML = lines
    .map((line) => `<div class="preset-detail-line">${escapeHtml(line)}</div>`)
    .join("");
}

$("queryForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = $("queryInput").value.trim();
  if (!query) return;

  $("errorBox").classList.add("hidden");
  $("answerCard").classList.add("hidden");
  $("latencySection").classList.add("hidden");
  $("sourcesSection").classList.add("hidden");

  const btn = $("submitBtn");
  btn.disabled = true;
  $("statusText").textContent = "Running retrieval + generation…";

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        preset: state.preset,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || res.statusText);
    }
    renderResult(data);
    $("statusText").textContent = "Done";
  } catch (err) {
    $("errorBox").textContent = err.message || String(err);
    $("errorBox").classList.remove("hidden");
    $("statusText").textContent = "";
  } finally {
    btn.disabled = false;
  }
});

function renderResult(data) {
  $("answerCard").classList.remove("hidden");
  $("answerBody").textContent = data.answer || "";
  renderBadges($("badges"), data);
  renderLatency($("latencyBreakdown"), data.latency_ms || {});
  if (data.latency_ms?.total != null) {
    $("latencySection").classList.remove("hidden");
  }
  renderSources($("sourcesList"), data.retrieved || []);
  if ((data.retrieved || []).length) {
    $("sourcesSection").classList.remove("hidden");
  }
}

loadConfig().catch((e) => {
  $("errorBox").textContent = "Failed to load config: " + e.message;
  $("errorBox").classList.remove("hidden");
});
