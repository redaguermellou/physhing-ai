"""Tests d'intégration FastAPI et journalisation d'audit."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from phishfusion.api import app
from phishfusion.audit import generate_markdown_report, log_analysis, read_audit_logs
from phishfusion.models.fusion import AnalysisResult


def test_audit_log_and_markdown_report(tmp_path: Path) -> None:
    audit_file = tmp_path / "audit.jsonl"
    dummy = AnalysisResult(
        verdict="PHISHING",
        risk_score=88.5,
        text_score=0.85,
        url_score=0.92,
        header_score=0.8,
        text_backend="tfidf_fallback",
        urls_analyzed=[{"url": "http://192.168.1.1/login", "score": 0.92}],
        signals=["URL utilise une adresse IP directe"],
        explanation="Verdict PHISHING.",
        verification_advice=["Ne cliquez pas sur le lien."],
        parsed_summary={"subject": "Test", "sender": "a@b.xyz", "sender_domain": "b.xyz", "reply_to_domain": "c.xyz"},
    )
    entry = log_analysis(dummy, "text", "sample", 12.3, audit_path=audit_file)
    assert entry["verdict"] == "PHISHING"
    logs = read_audit_logs(limit=10, audit_path=audit_file)
    assert len(logs) == 1
    assert logs[0]["input_hash"] == entry["input_hash"]

    md = generate_markdown_report(dummy)
    assert "# Rapport d'analyse PhishFusion AI" in md
    assert "PHISHING" in md


def test_fastapi_endpoints_when_models_exist() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    resp_analyze = client.post(
        "/analyze/text",
        json={
            "subject": "Facture mensuelle #12",
            "body": "Consultez votre facture sur https://billing.acme-cloud.com/invoices/12",
            "sender": "facturation@acme-cloud.com",
            "reply_to": "facturation@acme-cloud.com",
        },
    )
    assert resp_analyze.status_code == 200
    data = resp_analyze.json()
    assert "verdict" in data
    assert "risk_score" in data
    assert "signals" in data
