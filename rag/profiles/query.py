"""Domain-profile RAG queries (low_latency, privacy)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rag.corpus.external_sync import is_external_http_sync_allowed, sync_external_docs_with_index
from rag.llm.generate import CloudThenMockLLMClient, MockLLMClient, OpenAIChatClient, build_prompt
from rag.indexing.cache import load_index_cached
from rag.core.metrics import Timer
from rag.pipeline import _append_log
from rag.indexing.retrieve import retrieve_top_k
from rag.core.schemas import RetrievedChunk, utc_now_iso
from rag.core.timing import build_latency_payload
from rag.profiles.privacy.factory import PSEUDONYMIZATION_MODES, make_pseudonymizer
from rag.profiles.privacy.patterns import (
    DETECTOR_LEVELS,
    PII_LABELS_KO,
    PII_PATTERN_SETS,
    PII_REPLACEMENTS,
    PII_TYPES,
)
from rag.profiles.rerank import apply_rerank, resolve_retrieval_params

DEFAULT_PROFILES_PATH = Path("data/config/domain_profiles.json")
OFFICIAL_INDEX_DIR = "data/index/official"
PROFILE_NAMES = ("low_latency", "privacy")
UI_POLICIES = ("baseline", "low_latency", "privacy")

POLICY_LABELS: dict[str, str] = {
    "baseline": "Baseline",
    "low_latency": "Low latency",
    "privacy": "Privacy",
}

# Backward-compatible alias for scripts that import PROFILE_LABELS.
PROFILE_LABELS = {k: POLICY_LABELS[k] for k in PROFILE_NAMES}


def load_profiles(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_PROFILES_PATH
    if not p.exists():
        raise FileNotFoundError(f"Profile config not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


# Re-exported from rag.profiles.privacy.patterns (see imports above).
PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = PII_PATTERN_SETS["balanced"]


def redact_with_counts(text: str, level: str = "balanced") -> tuple[str, dict[str, int]]:
    """Mask PII patterns and return (masked_text, counts_by_type).

    ``level`` selects a detector operating point: conservative/balanced/aggressive.
    """
    patterns = PII_PATTERN_SETS.get(level, PII_PATTERN_SETS["balanced"])
    counts: dict[str, int] = {}
    for name, pattern, replacement in patterns:
        text, n = pattern.subn(replacement, text)
        if n:
            counts[name] = counts.get(name, 0) + n
    return text, counts


def redact_text(text: str, level: str = "balanced") -> str:
    return redact_with_counts(text, level=level)[0]


def merge_counts(target: dict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        target[k] = target.get(k, 0) + v


def format_masking_summary(total: dict[str, int]) -> str:
    items = [f"{PII_LABELS_KO.get(k, k)} {v}" for k, v in total.items() if v]
    body = ", ".join(items) if items else "마스킹된 개인정보 없음"
    return f"[마스킹 요약] {body}"


def apply_privacy_guard_with_counts(
    chunks: list[RetrievedChunk],
    pseudonymizer=None,
) -> tuple[list[RetrievedChunk], dict[str, int]]:
    if pseudonymizer is None:
        pseudonymizer = make_pseudonymizer("redaction")
    guarded: list[RetrievedChunk] = []
    counts: dict[str, int] = {}
    for c in chunks:
        masked, c_counts = pseudonymizer.tokenize_text(c.text)
        merge_counts(counts, c_counts)
        guarded.append(
            RetrievedChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                source_uri=c.source_uri,
                score=c.score,
                text=masked,
            )
        )
    return guarded, counts


def apply_privacy_guard(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return apply_privacy_guard_with_counts(chunks)[0]


def format_pseudonym_summary(
    mode: str,
    total: dict[str, int],
    detokenize_success_rate: float | None = None,
) -> str:
    items = [f"{PII_LABELS_KO.get(k, k)} {v}" for k, v in total.items() if v]
    body = ", ".join(items) if items else "처리된 개인정보 없음"
    mode_label = {"redaction": "마스킹", "vault": "Vault 가명화", "fpe": "FPE 가명화"}.get(mode, mode)
    extra = ""
    if detokenize_success_rate is not None and mode in ("vault", "fpe"):
        extra = f", 복원 성공률 {detokenize_success_rate:.0%}"
    return f"[{mode_label} 요약] {body}{extra}"


def normalize_privacy_mode(mode: str | None) -> str | None:
    """Return a valid pseudonymization mode, or None when privacy is off."""
    if not mode or str(mode).lower() in ("off", "none", ""):
        return None
    normalized = str(mode).lower()
    if normalized not in PSEUDONYMIZATION_MODES:
        return "redaction"
    return normalized


def build_masking_summary(
    pseudo_mode: str,
    query_counts: dict[str, int],
    context_counts: dict[str, int],
    answer_counts: dict[str, int],
    detokenize_stats=None,
) -> dict[str, Any]:
    total_counts: dict[str, int] = {}
    merge_counts(total_counts, query_counts)
    merge_counts(total_counts, context_counts)
    merge_counts(total_counts, answer_counts)
    detok_rate = detokenize_stats.success_rate if detokenize_stats else None
    session_detok_rate = detokenize_stats.session_success_rate if detokenize_stats else None
    return {
        "mode": pseudo_mode,
        "query": query_counts,
        "context": context_counts,
        "answer": answer_counts,
        "total": total_counts,
        "detokenize_success_rate": detok_rate,
        "detokenize_in_answer_success_rate": detok_rate,
        "detokenize_session_success_rate": session_detok_rate,
        "detokenize_tokens_in_answer": detokenize_stats.tokens_in_answer if detokenize_stats else None,
        "detokenize_unrestored": detokenize_stats.unrestored if detokenize_stats else [],
    }


def finalize_pseudonym_answer(
    answer: str,
    *,
    pseudo_mode: str,
    pseudonymizer,
    query_counts: dict[str, int],
    context_counts: dict[str, int],
) -> tuple[str, str, dict[str, int], dict[str, Any] | None, float]:
    """Return (answer, answer_raw, answer_counts, masking_summary, answer_postprocess_ms)."""
    answer_mask_timer = Timer()
    answer_counts: dict[str, int] = {}
    detokenize_stats = None
    answer_raw = answer
    if pseudo_mode in ("vault", "fpe"):
        answer, detokenize_stats = pseudonymizer.detokenize_text(answer)
        privacy_detokenize_ms = answer_mask_timer.elapsed_ms()
        privacy_answer_mask_ms = 0.0
    else:
        answer, answer_counts = redact_with_counts(answer)
        answer_raw = answer
        privacy_detokenize_ms = 0.0
        privacy_answer_mask_ms = answer_mask_timer.elapsed_ms()

    masking_summary = build_masking_summary(
        pseudo_mode,
        query_counts,
        context_counts,
        answer_counts,
        detokenize_stats,
    )
    detok_rate = detokenize_stats.success_rate if detokenize_stats else None
    answer = f"{answer}\n\n{format_pseudonym_summary(pseudo_mode, masking_summary['total'], detok_rate)}"
    answer_postprocess_ms = privacy_detokenize_ms + privacy_answer_mask_ms
    return answer, answer_raw, answer_counts, masking_summary, answer_postprocess_ms


def pick_llm(name: str = "auto"):
    """Select an LLM client by condition.

    - "mock": deterministic Mock LLM (no network, reproducible)
    - "cloud": OpenAI-compatible API only (raises on failure, no mock fallback)
    - "auto" (default): cloud first, mock fallback on failure
    """
    if name == "mock":
        return MockLLMClient()
    if name == "cloud":
        return OpenAIChatClient()
    return CloudThenMockLLMClient()


def infer_docs_dir_from_index(index_dir: str) -> str:
    p = Path(index_dir).resolve()
    return str(p.parent.parent / "docs" / p.name)


def resolve_docs_dir(profile: dict[str, Any], index_dir: str, meta: dict[str, Any]) -> Path:
    if profile.get("docs_dir"):
        return Path(str(profile["docs_dir"])).resolve()
    if meta.get("docs_dir"):
        return Path(str(meta["docs_dir"])).resolve()
    return Path(infer_docs_dir_from_index(index_dir)).resolve()


def external_sync_settings(profile: dict[str, Any]) -> dict[str, Any]:
    raw = profile.get("external_sync")
    if raw is None:
        return {"enabled": False, "sync_on_query": False, "timeout_sec": 15.0, "delay_sec": 0.05}
    if isinstance(raw, bool):
        return {"enabled": raw, "timeout_sec": 15.0, "delay_sec": 0.05}
    if isinstance(raw, dict):
        return {
            "enabled": bool(raw.get("enabled", False)),
            "sync_on_query": bool(raw.get("sync_on_query", False)),
            "timeout_sec": float(raw.get("timeout_sec", 15.0)),
            "delay_sec": float(raw.get("delay_sec", 0.05)),
        }
    return {"enabled": False, "sync_on_query": False, "timeout_sec": 15.0, "delay_sec": 0.05}


def run_profile_query(
    query: str,
    profile_name: str,
    profiles: dict[str, Any],
    llm_name: str,
    log_path: Path | str = "runs/domain_logs.jsonl",
    *,
    skip_external_sync: bool = False,
    sync_timeout_sec: float | None = None,
    sync_delay_sec: float | None = None,
    top_k: int | None = None,
    retrieval_k: int | None = None,
    pseudonymization_mode: str | None = None,
    prompt_suffix: str | None = None,
) -> dict[str, Any]:
    if profile_name not in profiles:
        raise KeyError(f"Unknown profile: {profile_name}")

    profile = profiles[profile_name]
    retrieval_k, top_k, rerank_mode, mmr_lambda = resolve_retrieval_params(
        profile_name,
        profile,
        top_k=top_k,
        retrieval_k=retrieval_k,
    )
    index_dir = str(profile.get("index_dir") or OFFICIAL_INDEX_DIR)

    total_timer = Timer()

    index_load_timer = Timer()
    loaded_index = load_index_cached(index_dir)
    index_load_ms = index_load_timer.elapsed_ms()
    meta = loaded_index["meta"]

    external_sync_summary: dict[str, Any] | None = None
    external_sync_ms = 0.0
    index_reload_ms = 0.0

    sync_cfg = external_sync_settings(profile) if profile.get("external_sync") is not None else None
    will_sync = bool(
        is_external_http_sync_allowed()
        and sync_cfg
        and sync_cfg["enabled"]
        and sync_cfg.get("sync_on_query")
        and not skip_external_sync
    )
    if will_sync:
        docs_dir = resolve_docs_dir(profile, index_dir, meta)
        sync_timer = Timer()
        external_sync_summary = sync_external_docs_with_index(
            docs_dir,
            index_dir,
            timeout_sec=sync_timeout_sec if sync_timeout_sec is not None else sync_cfg["timeout_sec"],
            delay_sec=sync_delay_sec if sync_delay_sec is not None else sync_cfg["delay_sec"],
        )
        external_sync_ms = sync_timer.elapsed_ms()
        if external_sync_summary.get("changed_rel_paths"):
            reload_timer = Timer()
            loaded_index = load_index_cached(index_dir)
            index_reload_ms = reload_timer.elapsed_ms()

    vector_search_timer = Timer()
    retrieved = retrieve_top_k(loaded_index, query=query, top_k=retrieval_k)
    vector_search_ms = vector_search_timer.elapsed_ms()

    profile_postprocess_ms = 0.0
    privacy_context_mask_ms = 0.0
    privacy_answer_mask_ms = 0.0
    privacy_query_mask_ms = 0.0
    privacy_tokenize_ms = 0.0
    privacy_detokenize_ms = 0.0
    context_counts: dict[str, int] = {}
    masking_summary: dict[str, Any] | None = None
    pseudonymizer = None
    pseudo_mode = "redaction"

    postprocess_timer = Timer()
    if profile_name == "low_latency":
        retrieved = retrieved[:top_k]
    elif profile_name == "privacy":
        retrieved = apply_rerank(
            retrieved,
            mode=rerank_mode,
            top_k=top_k,
            query=query,
            vectorizer=loaded_index["vectorizer"],
            mmr_lambda=mmr_lambda,
        )
        pseudo_mode = normalize_privacy_mode(
            pseudonymization_mode or profile.get("pseudonymization_mode")
        )
        if pseudo_mode is not None:
            pseudonymizer = make_pseudonymizer(pseudo_mode, session_key=query, level="balanced")
            mask_timer = Timer()
            retrieved, context_counts = apply_privacy_guard_with_counts(
                retrieved,
                pseudonymizer=pseudonymizer,
            )
            privacy_context_mask_ms = mask_timer.elapsed_ms()
        else:
            pseudo_mode = "off"
    else:
        retrieved = retrieved[:top_k]
    profile_postprocess_ms = postprocess_timer.elapsed_ms()

    # The privacy profile masks the user query before it ever reaches the LLM;
    # retrieval still uses the original query to preserve recall.
    prompt_query = query
    query_counts: dict[str, int] = {}
    if profile_name == "privacy" and pseudonymizer is not None:
        query_mask_timer = Timer()
        prompt_query, query_counts = pseudonymizer.tokenize_text(query)
        privacy_query_mask_ms = query_mask_timer.elapsed_ms()
        privacy_tokenize_ms = privacy_context_mask_ms + privacy_query_mask_ms

    prompt_build_timer = Timer()
    llm = pick_llm(llm_name)
    prompt = build_prompt(prompt_query, retrieved, suffix=prompt_suffix or "")
    prompt_build_ms = prompt_build_timer.elapsed_ms()
    prompt_chars = len(prompt)
    chunks_sent_to_llm = len(retrieved)

    answer, llm_request_ms = llm.generate_with_timing(prompt, retrieved)
    is_mock_answer = answer.startswith("[MOCK ANSWER]")
    answer_raw = answer

    answer_postprocess_ms = 0.0
    if profile_name == "privacy" and pseudonymizer is not None:
        answer, answer_raw, answer_counts, masking_summary, answer_postprocess_ms = finalize_pseudonym_answer(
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
        index_reload_ms=index_reload_ms,
        external_sync_ms=external_sync_ms,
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
        "profile": profile_name,
        "llm_mode_requested": llm_name,
        "is_mock_answer": is_mock_answer,
        "query": query,
        "answer": answer,
        "top_k": top_k,
        "retrieval_k": retrieval_k,
        "rerank_mode": rerank_mode if profile_name != "low_latency" else "none",
        "doc_ids": [x.doc_id for x in retrieved],
        "chunk_ids": [x.chunk_id for x in retrieved],
        "scores": [x.score for x in retrieved],
        "source_uris": [x.source_uri for x in retrieved],
        "latency_ms": latency_ms,
        "pseudonymization_mode": pseudo_mode if profile_name == "privacy" else None,
        "masking_summary": masking_summary,
        "external_sync": external_sync_summary,
    }
    _append_log(log_path, payload)

    return {
        "profile": profile_name,
        "llm_mode_requested": llm_name,
        "is_mock_answer": is_mock_answer,
        "query": query,
        "prompt_query": prompt_query,
        "answer": answer,
        "answer_raw": answer_raw,
        "top_k": top_k,
        "retrieval_k": retrieval_k,
        "rerank_mode": rerank_mode if profile_name != "low_latency" else "none",
        "retrieved": [r.__dict__ for r in retrieved],
        "latency_ms": latency_ms,
        "pseudonymization_mode": pseudo_mode if profile_name == "privacy" else None,
        "masking_summary": masking_summary,
        "external_sync": external_sync_summary,
    }
