"""Moteur de fusion multimodale et génération d'explications + conseils."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from phishfusion.config import (
    DEFAULT_FUSION_WEIGHTS,
    THRESHOLD_PHISHING,
    THRESHOLD_SUSPICIOUS,
)
from phishfusion.email_parser import ParsedEmail
from phishfusion.models.text_model import TextPhishingModel
from phishfusion.models.url_model import URL_MODEL_PATH, URLPhishingModel
from phishfusion.url_features import extract_url_signals

URGENCY_KEYWORDS = {
    "urgent", "immédiat", "immediat", "suspendu", "bloqué", "bloque", "expirer",
    "expire", "vérifier", "verifier", "verify", "suspended", "unauthorized",
    "mot de passe", "password", "identifiants", "credentials", "mfa", "otp",
    "facture impayée", "cliquer ici", "click here", "24 heures", "24 hours",
}


@dataclass
class AnalysisResult:
    """Résultat complet et explicable d'une analyse PhishFusion AI."""

    verdict: str
    risk_score: float
    text_score: float
    url_score: float
    header_score: float
    text_backend: str
    urls_analyzed: list[dict[str, float | str]] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    explanation: str = ""
    verification_advice: list[str] = field(default_factory=list)
    parsed_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "risk_score": round(self.risk_score, 2),
            "text_score": round(self.text_score, 4),
            "url_score": round(self.url_score, 4),
            "header_score": round(self.header_score, 4),
            "text_backend": self.text_backend,
            "urls_analyzed": self.urls_analyzed,
            "signals": self.signals,
            "explanation": self.explanation,
            "verification_advice": self.verification_advice,
            "parsed_summary": self.parsed_summary,
        }


def fuse_scores(
    text_score: float,
    url_score: float,
    header_score: float,
    has_urls: bool = True,
    weights: dict[str, float] | None = None,
) -> float:
    """Fusionne les scores texte, URL et en-têtes en une probabilité de phishing [0, 1]."""
    w = weights or DEFAULT_FUSION_WEIGHTS
    if not has_urls:
        # Si aucune URL n'est présente, renormaliser sur texte + en-têtes
        denom = w["text_score"] + w["header_score"]
        raw = (w["text_score"] * text_score + w["header_score"] * header_score) / max(denom, 1e-6)
        return float(min(max(raw, 0.0), 1.0))

    raw = (
        w["text_score"] * text_score
        + w["url_score"] * url_score
        + w["header_score"] * header_score
    )
    # Bonus de cohérence si deux modalités convergent fortement
    if text_score >= 0.65 and url_score >= 0.65:
        raw = min(1.0, raw + 0.08)
    return float(min(max(raw, 0.0), 1.0))


def classify_verdict(fused_prob: float) -> str:
    if fused_prob >= THRESHOLD_PHISHING:
        return "PHISHING"
    if fused_prob >= THRESHOLD_SUSPICIOUS:
        return "SUSPICIOUS"
    return "LEGITIMATE"


class PhishFusionAnalyzer:
    """Orchestrateur principal : parseur -> modèles texte/URL -> fusion -> explication."""

    def __init__(
        self,
        text_model: TextPhishingModel | None = None,
        url_model: URLPhishingModel | None = None,
    ) -> None:
        self.text_model = text_model or TextPhishingModel()
        if url_model is not None:
            self.url_model = url_model
        elif URL_MODEL_PATH.exists():
            self.url_model = URLPhishingModel.load(URL_MODEL_PATH)
        else:
            raise RuntimeError(
                "Modèle URL XGBoost introuvable. Exécutez `python scripts/train_and_eval.py`."
            )

    def analyze(self, parsed: ParsedEmail) -> AnalysisResult:
        combined_text = parsed.combined_text()
        text_score = self.text_model.predict_one(combined_text)
        url_score, url_details = self.url_model.score_email_urls(parsed.urls)
        header_score = parsed.header_risk_score

        fused_prob = fuse_scores(
            text_score=text_score,
            url_score=url_score,
            header_score=header_score,
            has_urls=bool(parsed.urls),
        )
        verdict = classify_verdict(fused_prob)

        signals: list[str] = list(parsed.header_signals)

        # Indices textuels explicables
        lower_text = combined_text.lower()
        matched_urgency = sorted({kw for kw in URGENCY_KEYWORDS if kw in lower_text})
        if matched_urgency:
            signals.append(
                f"Lexique d'urgence ou de sollicitation d'identifiants détecté : {', '.join(matched_urgency[:5])}."
            )

        top_terms = self.text_model.explain_terms(combined_text, top_k=4)
        if top_terms and text_score >= 0.45:
            terms_str = ", ".join(f"'{t}'" for t, _ in top_terms)
            signals.append(f"Termes NLP fortement corrélés au phishing : {terms_str}.")

        # Indices URL explicables (sans visite)
        for u in parsed.urls:
            signals.extend(extract_url_signals(u))

        if not signals:
            signals.append("Aucun indicateur technique ou sémantique critique détecté.")

        explanation = self._build_explanation(
            verdict=verdict,
            fused_prob=fused_prob,
            text_score=text_score,
            url_score=url_score,
            header_score=header_score,
            signals=signals,
            url_count=len(parsed.urls),
        )
        advice = self._build_advice(verdict=verdict, parsed=parsed)

        return AnalysisResult(
            verdict=verdict,
            risk_score=fused_prob * 100.0,
            text_score=text_score,
            url_score=url_score,
            header_score=header_score,
            text_backend=self.text_model.backend,
            urls_analyzed=url_details,
            signals=signals,
            explanation=explanation,
            verification_advice=advice,
            parsed_summary={
                "subject": parsed.subject,
                "sender": parsed.sender,
                "sender_domain": parsed.sender_domain,
                "reply_to_domain": parsed.reply_to_domain,
                "url_count": len(parsed.urls),
            },
        )

    @staticmethod
    def _build_explanation(
        verdict: str,
        fused_prob: float,
        text_score: float,
        url_score: float,
        header_score: float,
        signals: list[str],
        url_count: int,
    ) -> str:
        pct = round(fused_prob * 100, 1)
        url_part = (
            f"analyse URL ({round(url_score * 100, 1)}% sur {url_count} lien(s))"
            if url_count > 0
            else "aucune URL détectée"
        )
        header_part = f"cohérence en-têtes/HTML ({round(header_score * 100, 1)}%)"
        text_part = f"score NLP texte ({round(text_score * 100, 1)}%)"

        if verdict == "PHISHING":
            intro = f"Verdict PHISHING (risque {pct}/100) : convergence d'indices malveillants."
        elif verdict == "SUSPICIOUS":
            intro = f"Verdict SUSPICIOUS (risque {pct}/100) : plusieurs signaux ambigus nécessitent une vérification manuelle."
        else:
            intro = f"Verdict LEGITIMATE (risque {pct}/100) : aucun signal critique de phishing identifié."

        evidence = " | ".join(signals[:3])
        return f"{intro} Contributions — {text_part}, {url_part}, {header_part}. Preuves principales : {evidence}"

    @staticmethod
    def _build_advice(verdict: str, parsed: ParsedEmail) -> list[str]:
        if verdict == "LEGITIMATE":
            return [
                "Vérifiez toutefois l'expéditeur exact avant toute action sensible (paiement, mot de passe).",
                "En cas de doute sur un message commercial (spam), utilisez le désabonnement officiel sans fournir d'identifiants.",
            ]
        advice = [
            "Ne cliquez sur aucun lien contenu dans ce message et ne saisissez jamais vos identifiants ou codes MFA.",
            "Accédez au service concerné uniquement via un favori connu ou en saisissant l'adresse officielle manuellement.",
            "Vérifiez hors-bande (téléphone officiel ou canal interne) si une demande urgente est légitime.",
        ]
        if parsed.sender_domain:
            advice.append(
                f"Contrôlez les en-têtes SPF/DKIM/DMARC pour le domaine '{parsed.sender_domain}' et signalez l'email au SOC."
            )
        return advice
