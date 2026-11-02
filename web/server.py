"""FastAPI server for the RAG web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.llm.generate import CloudThenMockLLMClient
from rag.pipeline import query_pipeline
from rag.indexing.cache import warm_index_cache
from rag.indexing.index import migrate_numpy_index_to_faiss
from rag.profiles.query import (
    DEFAULT_PROFILES_PATH,
    OFFICIAL_INDEX_DIR,
    POLICY_LABELS,
    UI_POLICIES,
    load_profiles,
    run_profile_query,
)

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
OFFICIAL_INDEX = ROOT / OFFICIAL_INDEX_DIR

load_dotenv(ROOT / ".env")

_LLM = CloudThenMockLLMClient()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if _index_ready(OFFICIAL_INDEX):
        try:
            migrate_numpy_index_to_faiss(OFFICIAL_INDEX)
        except Exception:
            pass
        warm_index_cache(OFFICIAL_INDEX)
    yield


app = FastAPI(title="DRAG RAG", version="0.2.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _static_no_cache(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    policy: Literal["baseline", "low_latency", "privacy"] = "baseline"
    pseudonymization_mode: Literal["redaction", "vault", "fpe"] | None = None


def _index_ready(index_dir: str | Path) -> bool:
    p = Path(index_dir)
    return (p / "meta.json").exists() and (p / "chunks.json").exists()


def _policy_config(profiles: dict[str, Any], policy: str) -> dict[str, Any]:
    if policy == "baseline":
        cfg = profiles.get("baseline", {})
        return {
            "id": "baseline",
            "label": POLICY_LABELS["baseline"],
            "retrieval_k": cfg.get("retrieval_k"),
            "top_k": cfg.get("top_k"),
            "rerank": cfg.get("rerank", "mmr"),
            "policy": cfg.get("policy", []),
            "index_ready": _index_ready(OFFICIAL_INDEX),
        }
    cfg = profiles[policy]
    return {
        "id": policy,
        "label": POLICY_LABELS[policy],
        "retrieval_k": cfg.get("retrieval_k"),
        "top_k": cfg.get("top_k"),
        "rerank": cfg.get("rerank", "none"),
        "policy": cfg.get("policy", []),
        "pseudonymization_mode": cfg.get("pseudonymization_mode"),
        "pseudonymization_modes_available": cfg.get("pseudonymization_modes_available", []),
        "index_ready": _index_ready(OFFICIAL_INDEX),
    }


@app.get("/")
def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "index_dir": OFFICIAL_INDEX_DIR,
        "corpus": ["aws", "docker", "google_drive"],
        "index_ready": _index_ready(OFFICIAL_INDEX),
        "llm_mode": "auto",
    }


@app.get("/api/config")
def config() -> dict[str, Any]:
    profiles = load_profiles(ROOT / DEFAULT_PROFILES_PATH)
    return {
        "index_dir": OFFICIAL_INDEX_DIR,
        "corpus": ["aws", "docker", "google_drive"],
        "llm_mode": "auto",
        "policies": [_policy_config(profiles, name) for name in UI_POLICIES],
    }


@app.post("/api/query")
def run_query(body: QueryRequest) -> dict[str, Any]:
    q = body.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query is empty")

    if not _index_ready(OFFICIAL_INDEX):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Index not ready at {OFFICIAL_INDEX_DIR}. "
                "Run: python run_ingest.py --docs-dir data/docs --index-dir data/index/official"
            ),
        )

    try:
        profiles = load_profiles(ROOT / DEFAULT_PROFILES_PATH)

        if body.policy == "baseline":
            result = query_pipeline(
                query=q,
                index_dir=OFFICIAL_INDEX_DIR,
                log_path=ROOT / "runs/logs.jsonl",
                llm_client=_LLM,
                profiles=profiles,
            )
            return {
                "policy": "baseline",
                "llm_mode_requested": "auto",
                "index_dir": OFFICIAL_INDEX_DIR,
                **result,
            }

        if body.policy not in ("low_latency", "privacy"):
            raise HTTPException(status_code=400, detail=f"Unknown policy: {body.policy}")

        result = run_profile_query(
            query=q,
            profile_name=body.policy,
            profiles=profiles,
            llm_name="auto",
            log_path=ROOT / "runs/domain_logs.jsonl",
            skip_external_sync=True,
            pseudonymization_mode=body.pseudonymization_mode,
        )
        return {
            "policy": body.policy,
            "llm_mode_requested": "auto",
            "index_dir": OFFICIAL_INDEX_DIR,
            **result,
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
