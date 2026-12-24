"""Tests unitaires pour l'extraction statique de features URL."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from phishfusion.url_features import (
    URL_FEATURE_NAMES,
    extract_url_feature_dict,
    extract_url_feature_vector,
    extract_url_signals,
)


def test_url_feature_vector_length_matches_names() -> None:
    vec = extract_url_feature_vector("https://www.example.com/login")
    assert len(vec) == len(URL_FEATURE_NAMES)


def test_suspicious_url_flags_and_signals() -> None:
    url = "http://192.168.10.45/paypal/login/verify.php"
    feats = extract_url_feature_dict(url)
    assert feats["has_ip_host"] == 1.0
    assert feats["is_https"] == 0.0
    assert feats["brand_keyword_count"] >= 1.0
    assert feats["action_keyword_count"] >= 2.0

    signals = extract_url_signals(url)
    assert any("adresse IP" in s for s in signals)
    assert any("HTTP sans TLS" in s for s in signals)


def test_punycode_url_detection() -> None:
    url = "http://xn--impts-gouv-9fb.info/remboursement"
    feats = extract_url_feature_dict(url)
    assert feats["has_punycode"] == 1.0
    assert feats["suspicious_tld"] == 1.0
