"""Journalisation d'audit (JSONL) et génération de rapports d'analyse."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from phishfusion.config import AUDIT_LOG_PATH
from phishfusion.models.fusion import AnalysisResult


def log_analysis(
    result: AnalysisResult,
    source_type: str,
    raw_identifier: str,
    latency_ms: float,
    audit_path: Path = AUDIT_LOG_PATH,
) -> dict[str, Any]:
    """Enregistre chaque décision dans le journal d'audit JSONL."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    input_hash = hashlib.sha256(raw_identifier.encode("utf-8", errors="replace")).hexdigest()[:16]

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_type": source_type,
        "input_hash": input_hash,
        "verdict": result.verdict,
        "risk_score": round(result.risk_score, 2),
        "text_score": round(result.text_score, 4),
        "url_score": round(result.url_score, 4),
        "header_score": round(result.header_score, 4),
        "text_backend": result.text_backend,
        "url_count": len(result.urls_analyzed),
        "signals_count": len(result.signals),
        "signals": result.signals[:5],
        "latency_ms": round(latency_ms, 2),
    }
    with audit_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_audit_logs(limit: int = 50, audit_path: Path = AUDIT_LOG_PATH) -> list[dict[str, Any]]:
    """Lit les dernières entrées du journal d'audit (du plus récent au plus ancien)."""
    if not audit_path.exists():
        return []
    lines = audit_path.read_text(encoding="utf-8").splitlines()
    entries: list[dict[str, Any]] = []
    for line in reversed(lines[-limit:]):
        if line.strip():
            entries.append(json.loads(line))
    return entries


def generate_markdown_report(result: AnalysisResult) -> str:
    """Produit un rapport d'analyse structuré au format Markdown."""
    summary = result.parsed_summary
    urls_md = (
        "\n".join(f"- `{u['url']}` — score URL : **{u['score']}**" for u in result.urls_analyzed)
        or "- Aucune URL extraite"
    )
    signals_md = "\n".join(f"- {s}" for s in result.signals)
    advice_md = "\n".join(f"- {a}" for a in result.verification_advice)

    return f"""# Rapport d'analyse PhishFusion AI

- **Verdict** : `{result.verdict}`
- **Score de risque global** : **{round(result.risk_score, 2)} / 100**
- **Scores détaillés** : Texte = `{round(result.text_score, 4)}` (`{result.text_backend}`), URL = `{round(result.url_score, 4)}`, En-têtes/HTML = `{round(result.header_score, 4)}`

## Métadonnées de l'email
- **Sujet** : {summary.get('subject', '') or 'N/A'}
- **Expéditeur** : {summary.get('sender', '') or 'N/A'}
- **Domaine expéditeur** : `{summary.get('sender_domain', '') or 'N/A'}`
- **Domaine Reply-To** : `{summary.get('reply_to_domain', '') or 'N/A'}`

## URL extraites (analyse statique sans visite)
{urls_md}

## Signaux détectés
{signals_md}

## Explication
{result.explanation}

## Conseils de vérification
{advice_md}
"""
