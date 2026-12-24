"""Tests unitaires pour les modèles (Baseline, XGBoost URL, Fusion)."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from phishfusion.email_parser import parse_raw_input
from phishfusion.models.baseline import BaselinePhishingModel
from phishfusion.models.fusion import PhishFusionAnalyzer, classify_verdict, fuse_scores
from phishfusion.models.text_model import TextPhishingModel
from phishfusion.models.url_model import URLPhishingModel


def test_fusion_and_verdict_thresholds() -> None:
    assert classify_verdict(0.15) == "LEGITIMATE"
    assert classify_verdict(0.50) == "SUSPICIOUS"
    assert classify_verdict(0.80) == "PHISHING"

    high = fuse_scores(text_score=0.9, url_score=0.9, header_score=0.8, has_urls=True)
    low = fuse_scores(text_score=0.1, url_score=0.1, header_score=0.0, has_urls=True)
    assert high > 0.8
    assert low < 0.2


def test_in_memory_pipeline_distinguishes_phishing_from_legit(tmp_path: Path) -> None:
    texts = [
        "Votre facture mensuelle est disponible dans votre espace client.",
        "Offre promo -30% sur notre catalogue cette semaine.",
        "URGENT votre compte est suspendu, vérifiez votre mot de passe immédiatement.",
        "Action immédiate requise : confirmez vos identifiants bancaires et code MFA.",
    ]
    labels = [0, 0, 1, 1]
    baseline = BaselinePhishingModel().fit(texts, labels)
    b_path = baseline.save(tmp_path / "baseline.joblib")

    urls = [
        "https://billing.acme-cloud.com/invoices/1",
        "https://www.librairie-online.fr/promo",
        "http://192.168.10.45/bank/login/verify.php",
        "http://paypal-verify.micros0ft-support.xyz/auth/mfa",
    ]
    url_model = URLPhishingModel().fit(urls, labels)
    text_model = TextPhishingModel(
        checkpoint_dir=tmp_path / "no_ckpt",
        fallback_path=b_path,
        prefer_distilbert=False,
    )
    analyzer = PhishFusionAnalyzer(text_model=text_model, url_model=url_model)

    phish_email = parse_raw_input(
        subject="URGENT compte suspendu",
        body="Vérifiez votre mot de passe et code MFA immédiatement : http://192.168.10.45/bank/login/verify.php",
        sender="alert@bank-verify.xyz",
        reply_to="drop@collector.top",
    )
    res_phish = analyzer.analyze(phish_email)
    assert res_phish.verdict in {"PHISHING", "SUSPICIOUS"}
    assert res_phish.risk_score > 50.0
    assert len(res_phish.signals) >= 2
