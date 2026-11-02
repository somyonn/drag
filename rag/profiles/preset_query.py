"""UI preset RAG queries (triangle app)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag.core.metrics import Timer
from rag.core.schemas import utc_now_iso
from rag.core.timing import build_latency_payload
from rag.indexing.cache import load_index_cached
from rag.indexing.retrieve import retrieve_top_k
from rag.llm.generate import build_prompt
from rag.pipeline import _append_log
from rag.profiles.privacy.factory import make_pseudonymizer
from rag.profiles.query import (
    OFFICIAL_INDEX_DIR,
    apply_privacy_guard_with_counts,
    finalize_pseudonym_answer,
    normalize_privacy_mode,
    pick_llm,
)
from rag.profiles.rerank import apply_rerank

DEFAULT_PRESETS_PATH = Path("data/config/ui_presets.json")


def load_ui_presets(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_PRESETS_PATH
    if not p.exists():
        raise FileNotFoundError(f"UI presets config not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def get_preset_by_id(presets_config: dict[str, Any], preset_id: str) -> dict[str, Any]:
    for preset in presets_config.get("presets", []):
        if preset.get("id") == preset_id:
            return preset
    raise KeyError(f"Unknown preset: {preset_id}")


def run_preset_query(
    query: str,
    preset: dict[str, Any],
    *,
    index_dir: str = OFFICIAL_INDEX_DIR,
    llm_name: str = "auto",
    log_path: Path | str = "runs/app_logs.jsonl",
) -> dict[str, Any]:
    retrieval_k = int(preset["retrieval_k"])
    top_k = int(preset["top_k"])
    rerank_mode = str(preset.get("rerank", "none")).lower()
    mmr_lambda = float(preset.get("mmr_lambda", 0.7))
    pseudo_mode = normalize_privacy_mode(str(preset.get("privacy_mode", "off")))
    preset_id = str(preset.get("id", "balanced"))

    total_timer = Timer()

    index_load_timer = Timer()
    loaded_index = load_index_cached(index_dir)
    index_load_ms = index_load_timer.elapsed_ms()

    vector_search_timer = Timer()
    retrieved = retrieve_top_k(loaded_index, query=query, top_k=retrieval_k)
    vector_search_ms = vector_search_timer.elapsed_ms()

    postprocess_timer = Timer()
    if rerank_mode == "none":
        retrieved = retrieved[:top_k]
    else:
        retrieved = apply_rerank(
            retrieved,
            mode=rerank_mode,
            top_k=top_k,
            query=query,
            vectorizer=loaded_index["vectorizer"],
            mmr_lambda=mmr_lambda,
        )
    profile_postprocess_ms = postprocess_timer.elapsed_ms()

    privacy_context_mask_ms = 0.0
    privacy_query_mask_ms = 0.0
    privacy_answer_mask_ms = 0.0
    privacy_tokenize_ms = 0.0
    privacy_detokenize_ms = 0.0
    context_counts: dict[str, int] = {}
    query_counts: dict[str, int] = {}
    masking_summary: dict[str, Any] | None = None
    pseudonymizer = None

    if pseudo_mode is not None:
        pseudonymizer = make_pseudonymizer(pseudo_mode, session_key=query, level="balanced")
        mask_timer = Timer()
        retrieved, context_counts = apply_privacy_guard_with_counts(
            retrieved,
            pseudonymizer=pseudonymizer,
        )
        privacy_context_mask_ms = mask_timer.elapsed_ms()

    prompt_query = query
    if pseudonymizer is not None:
        query_mask_timer = Timer()
        prompt_query, query_counts = pseudonymizer.tokenize_text(query)
        privacy_query_mask_ms = query_mask_timer.elapsed_ms()
        privacy_tokenize_ms = privacy_context_mask_ms + privacy_query_mask_ms

    prompt_build_timer = Timer()
    llm = pick_llm(llm_name)
    prompt = build_prompt(prompt_query, retrieved)
    prompt_build_ms = prompt_build_timer.elapsed_ms()
    prompt_chars = len(prompt)
    chunks_sent_to_llm = len(retrieved)

    answer, llm_request_ms = llm.generate_with_timing(prompt, retrieved)
    is_mock_answer = answer.startswith("[MOCK ANSWER]")
    answer_raw = answer
    answer_postprocess_ms = 0.0

    if pseudonymizer is not None and pseudo_mode is not None:
        answer, answer_raw, _answer_counts, masking_summary, answer_postprocess_ms = finalize_pseudonym_answer(
            answer,
            pseudo_mode=pseudo_mode,
            pseudonymizer=pseudonymizer,
            query_counts=query_counts,
            context_counts=context_counts,
        )
        if pseudo_mode in ("vault", "fpe"):
            privacy_detokenize_ms = answer_postprocess_ms
        else:
            privacy_answer_mask_ms = answer_postprocess_ms

    total_latency = total_timer.elapsed_ms()
    latency_ms = build_latency_payload(
        total_ms=total_latency,
        index_load_ms=index_load_ms,
        vector_search_ms=vector_search_ms,
        profile_postprocess_ms=profile_postprocess_ms,
        privacy_context_mask_ms=privacy_context_mask_ms,
        privacy_query_mask_ms=privacy_query_mask_ms,
        prompt_build_ms=prompt_build_ms,
        llm_request_ms=llm_request_ms,
        answer_postprocess_ms=answer_postprocess_ms,
        privacy_answer_mask_ms=privacy_answer_mask_ms,
        privacy_tokenize_ms=privacy_tokenize_ms,
        privacy_detokenize_ms=privacy_detokenize_ms,
        chunks_sent_to_llm=chunks_sent_to_llm,
        prompt_chars=prompt_chars,
    )

    payload = {
        "timestamp": utc_now_iso(),
        "preset": preset_id,
        "privacy_mode": pseudo_mode or "off",
        "llm_mode_requested": llm_name,
        "is_mock_answer": is_mock_answer,
        "query": query,
        "answer": answer,
        "top_k": top_k,
        "retrieval_k": retrieval_k,
        "rerank_mode": rerank_mode,
        "latency_ms": latency_ms,
        "pseudonymization_mode": pseudo_mode,
        "masking_summary": masking_summary,
    }
    _append_log(log_path, payload)

    return {
        "preset": preset_id,
        "preset_label": preset.get("label", preset_id),
        "privacy_mode": pseudo_mode or "off",
        "llm_mode_requested": llm_name,
        "is_mock_answer": is_mock_answer,
        "query": query,
        "prompt_query": prompt_query,
        "answer": answer,
        "answer_raw": answer_raw,
        "top_k": top_k,
        "retrieval_k": retrieval_k,
        "rerank_mode": rerank_mode,
        "retrieved": [r.__dict__ for r in retrieved],
        "latency_ms": latency_ms,
        "pseudonymization_mode": pseudo_mode,
        "masking_summary": masking_summary,
    }
