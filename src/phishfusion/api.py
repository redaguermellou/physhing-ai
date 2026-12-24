"""API REST FastAPI pour PhishFusion AI."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from phishfusion import __version__
from phishfusion.audit import generate_markdown_report, log_analysis, read_audit_logs
from phishfusion.email_parser import parse_eml_bytes, parse_raw_input
from phishfusion.models.fusion import PhishFusionAnalyzer

logger = logging.getLogger("phishfusion.api")

MAX_EML_BYTES = 5 * 1024 * 1024  # 5 MB limit for uploaded .eml files

app = FastAPI(
    title="PhishFusion AI API",
    description="Analyseur multimodal (Email + URL) explicable pour la détection de phishing.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_ANALYZER: PhishFusionAnalyzer | None = None


def get_analyzer() -> PhishFusionAnalyzer:
    global _ANALYZER
    if _ANALYZER is None:
        _ANALYZER = PhishFusionAnalyzer()
        logger.info("PhishFusionAnalyzer initialized (backend=%s)", _ANALYZER.text_model.backend)
    return _ANALYZER


class TextAnalyzeRequest(BaseModel):
    subject: str = Field(default="", description="Objet de l'email")
    body: str = Field(..., min_length=1, max_length=200_000, description="Corps de l'email (texte ou HTML)")
    sender: str = Field(default="", max_length=320, description="Adresse expéditeur")
    reply_to: str = Field(default="", max_length=320, description="Adresse Reply-To")
    urls: list[str] = Field(default_factory=list, max_length=100, description="URL additionnelles à analyser")


@app.get("/health")
def health() -> dict[str, Any]:
    analyzer = get_analyzer()
    return {
        "status": "ok",
        "version": __version__,
        "text_backend": analyzer.text_model.backend,
    }


@app.post("/analyze/text")
def analyze_text(payload: TextAnalyzeRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    analyzer = get_analyzer()
    parsed = parse_raw_input(
        subject=payload.subject,
        body=payload.body,
        sender=payload.sender,
        reply_to=payload.reply_to,
        explicit_urls=payload.urls,
    )
    result = analyzer.analyze(parsed)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    log_analysis(
        result=result,
        source_type="text",
        raw_identifier=f"{payload.subject}\n{payload.body}",
        latency_ms=latency_ms,
    )
    return result.to_dict()


@app.post("/analyze/eml")
async def analyze_eml(file: UploadFile = File(...)) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Fichier .eml vide.")
    if len(raw_bytes) > MAX_EML_BYTES:
        raise HTTPException(status_code=413, detail="Fichier .eml trop volumineux (max 5 Mo).")
    t0 = time.perf_counter()
    analyzer = get_analyzer()
    parsed = parse_eml_bytes(raw_bytes)
    result = analyzer.analyze(parsed)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    log_analysis(
        result=result,
        source_type="eml",
        raw_identifier=raw_bytes.decode("utf-8", errors="replace"),
        latency_ms=latency_ms,
    )
    return result.to_dict()


@app.post("/report", response_class=PlainTextResponse)
def report_from_text(payload: TextAnalyzeRequest) -> str:
    analyzer = get_analyzer()
    parsed = parse_raw_input(
        subject=payload.subject,
        body=payload.body,
        sender=payload.sender,
        reply_to=payload.reply_to,
        explicit_urls=payload.urls,
    )
    result = analyzer.analyze(parsed)
    return generate_markdown_report(result)


@app.get("/audit/logs")
def get_audit_logs(limit: int = 50) -> dict[str, Any]:
    bounded_limit = max(1, min(limit, 500))
    entries = read_audit_logs(limit=bounded_limit)
    return {"count": len(entries), "entries": entries}
