export function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function fmtMs(n, precise = false) {
  if (n == null || Number.isNaN(n)) return "—";
  if (precise) return `${Number(n).toFixed(3)} ms`;
  return `${Number(n).toFixed(1)} ms`;
}

export function shortPath(uri) {
  if (!uri) return "";
  const parts = uri.split("/");
  return parts.length > 2 ? parts.slice(-2).join("/") : uri;
}

export function addBadge(container, text, extraClass = "") {
  const span = document.createElement("span");
  span.className = "badge " + extraClass;
  span.textContent = text;
  container.appendChild(span);
}

export function renderBadges(container, data) {
  container.innerHTML = "";
  if (data.preset_label || data.preset) {
    addBadge(container, data.preset_label || data.preset);
  }
  if (data.privacy_mode) {
    addBadge(container, `privacy: ${data.privacy_mode}`);
  }
  if (data.is_mock_answer) {
    addBadge(container, "mock LLM", "mock");
  }
  addBadge(container, "llm: auto");
  if (data.rerank_mode) {
    addBadge(container, `rerank: ${data.rerank_mode}`);
  }
  if (data.retrieval_k != null && data.top_k != null) {
    if (data.retrieval_k === data.top_k) {
      addBadge(container, `k=${data.top_k}`);
    } else {
      addBadge(container, `retrieve ${data.retrieval_k} → top-k ${data.top_k}`);
    }
  }
  const gen = data.latency_ms?.generation_ms;
  if (gen?.chunks_sent_to_llm != null) {
    addBadge(container, `${gen.chunks_sent_to_llm} chunks to LLM`);
  }
}

export function renderLatency(root, lat) {
  if (!lat || lat.total == null) return;
  const ret = lat.retrieval_ms || {};
  const gen = lat.generation_ms || {};
  const sections = [];

  sections.push({
    title: "End-to-end",
    rows: [{ label: "Total", value: lat.total, total: true }],
  });

  const retrievalRows = [
    { label: "Retrieval total", value: lat.retrieval ?? ret.total, total: true },
    { label: "Vector search", value: ret.vector_search_ms, sub: true },
    { label: "Profile post-process (rerank)", value: ret.profile_postprocess_ms, sub: true },
  ];
  if (ret.privacy_tokenize_ms > 0) {
    retrievalRows.push({
      label: "Privacy: tokenize (context + query)",
      value: ret.privacy_tokenize_ms,
      sub: true,
      precise: true,
    });
  }
  sections.push({ title: "Retrieval", rows: retrievalRows });

  const generationRows = [
    { label: "LLM request", value: gen.llm_request_ms ?? lat.generation, total: true },
    { label: "Build prompt", value: gen.prompt_build_ms, sub: true },
  ];
  if (gen.privacy_detokenize_ms > 0) {
    generationRows.push({
      label: "Privacy: detokenize answer",
      value: gen.privacy_detokenize_ms,
      sub: true,
      precise: true,
    });
  }
  if (gen.privacy_answer_mask_ms > 0) {
    generationRows.push({
      label: "Privacy: mask answer",
      value: gen.privacy_answer_mask_ms,
      sub: true,
      precise: true,
    });
  }
  sections.push({ title: "Generation", rows: generationRows });

  root.innerHTML = sections
    .map(
      (sec) => `
    <div class="latency-group">
      <h3>${escapeHtml(sec.title)}</h3>
      ${sec.rows
        .filter((r) => r.note || (r.value != null && (r.total || r.sub || r.value > 0)))
        .map(
          (r) => `
        <div class="latency-row ${r.total ? "total-row" : ""} ${r.sub ? "sub" : ""}">
          <span class="label">${escapeHtml(r.label)}</span>
          <span class="value">${r.note ? escapeHtml(r.note) : fmtMs(r.value, r.precise)}</span>
        </div>`
        )
        .join("")}
    </div>`
    )
    .join("");
}

export function renderSources(list, chunks) {
  list.innerHTML = chunks
    .map(
      (c, i) => `
      <div class="source-item">
        <header>
          <span>#${i + 1} ${escapeHtml(shortPath(c.source_uri))}</span>
          <span class="score">${(c.score ?? 0).toFixed(3)}</span>
        </header>
        <p>${escapeHtml(c.text || "")}</p>
      </div>`
    )
    .join("");
}
