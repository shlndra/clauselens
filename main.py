"""FastAPI entrypoint for ClauseLens (Vercel Serverless + local Uvicorn)."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clauselens.config import SAMPLES_DIR, GenAIMode, Settings  # noqa: E402
from clauselens.genai_brief import _build_clause_digest  # noqa: E402
from clauselens.nlp.classifier import get_clause_classifier  # noqa: E402
from clauselens.nlp.loader import load_text_from_bytes  # noqa: E402
from clauselens.pipeline import ClauseLensPipeline  # noqa: E402

app = FastAPI(
    title="ClauseLens API",
    version="0.1.0",
    description="NLP-first Contract & Policy Clause Analyzer (~90% classic NLP + ~10% bounded GenAI).",
)

PUBLIC_INDEX = ROOT_DIR / "public" / "index.html"


class AnalyzeTextRequest(BaseModel):
    document_name: str = Field(default="Custom Agreement", max_length=160)
    text: str = Field(min_length=10, max_length=250_000)
    genai_mode: GenAIMode = "auto"
    max_genai_clauses: int = Field(default=3, ge=0, le=8)
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None


class CompareRequest(BaseModel):
    doc_a_name: str = Field(default="Document A", max_length=160)
    doc_a_text: str = Field(min_length=10, max_length=250_000)
    doc_b_name: str = Field(default="Document B", max_length=160)
    doc_b_text: str = Field(min_length=10, max_length=250_000)


def _resolve_samples_dir() -> Path:
    local_samples = ROOT_DIR / "data" / "samples"
    return local_samples if local_samples.is_dir() else SAMPLES_DIR


def _build_pipeline(
    genai_mode: GenAIMode,
    max_genai_clauses: int,
    groq_api_key: str | None = None,
    gemini_api_key: str | None = None,
    openai_api_key: str | None = None,
) -> ClauseLensPipeline:
    settings = Settings.from_env(
        genai_mode_override=genai_mode,
        max_genai_clauses_override=max_genai_clauses,
    )
    if groq_api_key and groq_api_key.strip():
        settings.groq_api_key = groq_api_key.strip()
    if gemini_api_key and gemini_api_key.strip():
        settings.gemini_api_key = gemini_api_key.strip()
    if openai_api_key and openai_api_key.strip():
        settings.openai_api_key = openai_api_key.strip()
    return ClauseLensPipeline(settings=settings)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_index() -> HTMLResponse:
    if PUBLIC_INDEX.is_file():
        return HTMLResponse(PUBLIC_INDEX.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>ClauseLens API</h1><p>Open <a href='/docs'>/docs</a> for API reference.</p>")


@app.get("/api/health")
def health_check() -> dict[str, object]:
    clf = get_clause_classifier()
    samples_dir = _resolve_samples_dir()
    sample_files = sorted(p.name for p in samples_dir.glob("*.txt")) if samples_dir.is_dir() else []
    return {
        "status": "ok",
        "service": "clauselens",
        "classifier_cv_accuracy": clf.cv_accuracy,
        "classifier_cv_macro_f1": clf.cv_macro_f1,
        "samples": sample_files,
    }


@app.get("/api/samples")
def list_samples() -> dict[str, list[dict[str, object]]]:
    samples_dir = _resolve_samples_dir()
    items: list[dict[str, object]] = []
    if samples_dir.is_dir():
        for path in sorted(samples_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            items.append(
                {
                    "name": path.name,
                    "word_count": len(text.split()),
                    "text": text,
                }
            )
    return {"samples": items}


@app.post("/api/analyze")
def analyze_text(payload: AnalyzeTextRequest) -> JSONResponse:
    pipeline = _build_pipeline(
        genai_mode=payload.genai_mode,
        max_genai_clauses=payload.max_genai_clauses,
        groq_api_key=payload.groq_api_key,
        gemini_api_key=payload.gemini_api_key,
        openai_api_key=payload.openai_api_key,
    )
    report = pipeline.analyze_text(payload.text, document_name=payload.document_name)
    digests = [_build_clause_digest(c) for c in report.clauses if c.genai_brief is not None]
    return JSONResponse(
        content={
            "report": report.model_dump(mode="json"),
            "genai_digests": digests,
        }
    )


@app.post("/api/analyze-file")
async def analyze_uploaded_file(
    file: UploadFile = File(...),
    genai_mode: GenAIMode = Form("auto"),
    max_genai_clauses: int = Form(3),
    groq_api_key: str = Form(""),
    gemini_api_key: str = Form(""),
    openai_api_key: str = Form(""),
) -> JSONResponse:
    filename = file.filename or "uploaded.txt"
    raw_bytes = await file.read()
    if len(raw_bytes) > 4_000_000:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 4 MB limit.")
    try:
        text = load_text_from_bytes(filename, raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not text.strip():
        raise HTTPException(status_code=400, detail="Uploaded file contains no readable text.")

    pipeline = _build_pipeline(
        genai_mode=genai_mode,
        max_genai_clauses=max(0, min(8, max_genai_clauses)),
        groq_api_key=groq_api_key or None,
        gemini_api_key=gemini_api_key or None,
        openai_api_key=openai_api_key or None,
    )
    report = pipeline.analyze_text(text, document_name=filename)
    digests = [_build_clause_digest(c) for c in report.clauses if c.genai_brief is not None]
    return JSONResponse(
        content={
            "report": report.model_dump(mode="json"),
            "genai_digests": digests,
        }
    )


@app.post("/api/compare")
def compare_documents(payload: CompareRequest) -> JSONResponse:
    pipeline = ClauseLensPipeline.with_mode(genai_mode="off")
    comparison = pipeline.compare_texts(
        payload.doc_a_text,
        payload.doc_a_name,
        payload.doc_b_text,
        payload.doc_b_name,
    )
    return JSONResponse(content=comparison.model_dump(mode="json"))
