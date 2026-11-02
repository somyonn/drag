"""FastAPI server for the triangle preset app UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.indexing.cache import warm_index_cache
from rag.indexing.index import migrate_numpy_index_to_faiss
from rag.profiles.preset_query import get_preset_by_id, load_ui_presets, run_preset_query
from rag.profiles.query import OFFICIAL_INDEX_DIR

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
PRESETS_PATH = ROOT / "data/config/ui_presets.json"
OFFICIAL_INDEX = ROOT / OFFICIAL_INDEX_DIR

load_dotenv(ROOT / ".env")

PresetId = Literal[
    "low_latency",
    "privacy_k",
    "accuracy",
    "low_privacy",
    "privacy_accuracy",
    "balanced",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if _index_ready(OFFICIAL_INDEX):
        try:
            migrate_numpy_index_to_faiss(OFFICIAL_INDEX)
        except Exception:
            pass
        warm_index_cache(OFFICIAL_INDEX)
    yield


app = FastAPI(title="DRAG App", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _static_no_cache(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _index_ready(index_dir: str | Path) -> bool:
    p = Path(index_dir)
    return (p / "meta.json").exists() and (p / "chunks.json").exists()


def _privacy_label(mode: str) -> str:
    return {
        "off": "가명화 없음",
        "redaction": "Redaction",
        "vault": "Vault",
        "fpe": "FPE",
    }.get(mode, mode)


def _preset_meta(preset: dict[str, Any], index_ready: bool) -> dict[str, Any]:
    rk = preset["retrieval_k"]
    tk = preset["top_k"]
    rerank = preset.get("rerank", "none")
    privacy_mode = preset.get("privacy_mode", "off")
    if rk == tk and rerank == "none":
        retrieval_line = f"k = {tk}"
    elif rk == tk:
        retrieval_line = f"k = {tk}"
    else:
        retrieval_line = f"retrieve {rk} → top-k {tk}"
    detail_lines = [
        retrieval_line,
        f"rerank: {rerank}",
        f"가명화: {_privacy_label(str(privacy_mode))}",
    ]
    retrieval_summary = " · ".join(detail_lines)
    return {
        "id": preset["id"],
        "label": preset["label"],
        "retrieval_k": rk,
        "top_k": tk,
        "rerank": rerank,
        "privacy_mode": privacy_mode,
        "detail_lines": detail_lines,
        "retrieval_summary": retrieval_summary,
        "triangle": preset.get("triangle", {}),
        "index_ready": index_ready,
    }


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    preset: PresetId = "balanced"


@app.get("/")
def index_page() -> FileResponse:
    response = FileResponse(STATIC_DIR / "index.html")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "index_dir": OFFICIAL_INDEX_DIR,
        "index_ready": _index_ready(OFFICIAL_INDEX),
        "llm_mode": "auto",
    }


@app.get("/api/config")
def config() -> dict[str, Any]:
    presets_config = load_ui_presets(PRESETS_PATH)
    index_ready = _index_ready(OFFICIAL_INDEX)
    return {
        "index_dir": OFFICIAL_INDEX_DIR,
        "llm_mode": "auto",
        "default_preset": presets_config.get("default_preset", "balanced"),
        "presets": [_preset_meta(p, index_ready) for p in presets_config.get("presets", [])],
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
        presets_config = load_ui_presets(PRESETS_PATH)
        preset = get_preset_by_id(presets_config, body.preset)
        result = run_preset_query(
            query=q,
            preset=preset,
            index_dir=OFFICIAL_INDEX_DIR,
            llm_name="auto",
            log_path=ROOT / "runs/app_logs.jsonl",
        )
        return {
            "index_dir": OFFICIAL_INDEX_DIR,
            **result,
        }
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
