"""Tests unitaires pour le parseur d'emails (.eml et texte brut)."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from phishfusion.email_parser import parse_eml_bytes, parse_raw_input


def test_parse_phishing_eml_detects_mismatches_and_urls() -> None:
    eml_path = ROOT_DIR / "data" / "samples" / "phishing_microsoft_mfa.eml"
    parsed = parse_eml_bytes(eml_path.read_bytes())

    assert parsed.sender_domain == "micros0ft-support.xyz"
    assert parsed.reply_to_domain == "external-drop.xyz"
    assert "http://login-microsoft-verify.micros0ft-support.xyz/auth/mfa?token=991" in parsed.urls
    assert any(a.domain_mismatch for a in parsed.anchors)
    assert parsed.header_risk_score >= 0.8
    assert len(parsed.header_signals) >= 2


def test_parse_legit_eml_has_low_header_risk() -> None:
    eml_path = ROOT_DIR / "data" / "samples" / "legit_invoice.eml"
    parsed = parse_eml_bytes(eml_path.read_bytes())

    assert parsed.sender_domain == "acme-cloud.com"
    assert parsed.reply_to_domain == "acme-cloud.com"
    assert parsed.header_risk_score == 0.0
    assert parsed.urls == ["https://billing.acme-cloud.com/invoices/4821"]


def test_parse_raw_input_extracts_explicit_and_inline_urls() -> None:
    parsed = parse_raw_input(
        subject="Test",
        body="Voir https://example.com/path",
        sender="a@example.com",
        reply_to="b@other.xyz",
        explicit_urls=["http://192.168.1.10/login"],
    )
    assert "https://example.com/path" in parsed.urls
    assert "http://192.168.1.10/login" in parsed.urls
    assert parsed.header_risk_score > 0.0
