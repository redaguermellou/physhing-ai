"""Parseur d'emails (.eml ou texte brut) avec extraction passive des URL.

Garantie de sécurité : aucune URL n'est jamais visitée, résolue via DNS ou fetchée.
"""

from __future__ import annotations

import email
from email import policy
from email.message import EmailMessage
from email.utils import parseaddr
import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup
import tldextract

URL_REGEX = re.compile(
    r"https?://[^\s<>\"'\]\)]+",
    re.IGNORECASE,
)

# Use an offline TLDExtract instance so no network call is made at runtime.
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


@dataclass
class AnchorLink:
    """Lien extrait d'une balise HTML <a href>."""

    text: str
    href: str
    text_domain: str = ""
    href_domain: str = ""
    domain_mismatch: bool = False


@dataclass
class ParsedEmail:
    """Représentation structurée d'un email analysé."""

    subject: str
    sender: str
    sender_domain: str
    reply_to: str
    reply_to_domain: str
    return_path: str
    auth_results: str
    body_text: str
    body_html: str
    urls: list[str] = field(default_factory=list)
    anchors: list[AnchorLink] = field(default_factory=list)
    header_signals: list[str] = field(default_factory=list)
    header_risk_score: float = 0.0

    def combined_text(self) -> str:
        """Retourne le texte combiné (sujet + corps) pour les modèles NLP."""
        parts = [self.subject.strip(), self.body_text.strip()]
        return "\n".join(p for p in parts if p)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "sender": self.sender,
            "sender_domain": self.sender_domain,
            "reply_to": self.reply_to,
            "reply_to_domain": self.reply_to_domain,
            "return_path": self.return_path,
            "auth_results": self.auth_results,
            "body_text": self.body_text,
            "urls": self.urls,
            "anchors": [
                {
                    "text": a.text,
                    "href": a.href,
                    "domain_mismatch": a.domain_mismatch,
                }
                for a in self.anchors
            ],
            "header_signals": self.header_signals,
            "header_risk_score": round(self.header_risk_score, 4),
        }


def _extract_domain_from_address(address_header: str) -> str:
    _, addr = parseaddr(address_header or "")
    if "@" not in addr:
        return ""
    domain_part = addr.split("@", 1)[1].strip().lower()
    ext = _TLD_EXTRACTOR(domain_part)
    return f"{ext.domain}.{ext.suffix}".strip(".") if ext.suffix else domain_part


def _extract_registered_domain(url_or_text: str) -> str:
    ext = _TLD_EXTRACTOR(url_or_text)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return (ext.domain or "").lower()


def _clean_url(raw_url: str) -> str:
    return raw_url.strip().rstrip(".,;:!?\"'")


def _extract_from_html(html_content: str) -> tuple[str, list[str], list[AnchorLink]]:
    soup = BeautifulSoup(html_content, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()

    anchors: list[AnchorLink] = []
    urls: list[str] = []

    for a_tag in soup.find_all("a", href=True):
        href = _clean_url(str(a_tag["href"]))
        if not href.lower().startswith(("http://", "https://")):
            continue
        anchor_text = a_tag.get_text(" ", strip=True)
        href_domain = _extract_registered_domain(href)
        text_domain = ""
        mismatch = False
        if URL_REGEX.search(anchor_text) or "." in anchor_text:
            candidate_match = URL_REGEX.search(anchor_text)
            candidate = candidate_match.group(0) if candidate_match else anchor_text
            text_domain = _extract_registered_domain(candidate)
            if text_domain and href_domain and text_domain != href_domain:
                mismatch = True
        anchors.append(
            AnchorLink(
                text=anchor_text[:120],
                href=href,
                text_domain=text_domain,
                href_domain=href_domain,
                domain_mismatch=mismatch,
            )
        )
        urls.append(href)

    plain_from_html = soup.get_text(separator="\n")
    plain_lines = [line.strip() for line in plain_from_html.splitlines() if line.strip()]
    return "\n".join(plain_lines), urls, anchors


def _compute_header_signals(
    sender_domain: str,
    reply_to_domain: str,
    return_path: str,
    auth_results: str,
    anchors: list[AnchorLink],
) -> tuple[list[str], float]:
    signals: list[str] = []
    score = 0.0

    if sender_domain and reply_to_domain and sender_domain != reply_to_domain:
        signals.append(
            f"Incohérence d'en-tête : domaine expéditeur ({sender_domain}) différent du Reply-To ({reply_to_domain})."
        )
        score += 0.45

    return_path_domain = _extract_domain_from_address(return_path)
    if sender_domain and return_path_domain and sender_domain != return_path_domain:
        signals.append(
            f"Return-Path ({return_path_domain}) différent du domaine expéditeur ({sender_domain})."
        )
        score += 0.20

    auth_lower = (auth_results or "").lower()
    if "spf=fail" in auth_lower or "dkim=fail" in auth_lower or "dmarc=fail" in auth_lower:
        signals.append("Échec d'authentification email détecté dans Authentication-Results (SPF/DKIM/DMARC fail).")
        score += 0.35

    mismatched_anchors = [a for a in anchors if a.domain_mismatch]
    if mismatched_anchors:
        first = mismatched_anchors[0]
        signals.append(
            f"Lien trompeur HTML : le texte affiché évoque '{first.text_domain}' mais pointe vers '{first.href_domain}'."
        )
        score += 0.45

    return signals, min(score, 1.0)


def parse_eml_bytes(raw_bytes: bytes) -> ParsedEmail:
    """Parse un fichier .eml brut sans jamais exécuter ni charger de ressources externes."""
    msg: EmailMessage = email.message_from_bytes(raw_bytes, policy=policy.default)

    subject = str(msg.get("Subject", "") or "")
    sender = str(msg.get("From", "") or "")
    reply_to = str(msg.get("Reply-To", "") or "")
    return_path = str(msg.get("Return-Path", "") or "")
    auth_results = str(msg.get("Authentication-Results", "") or "")

    plain_parts: list[str] = []
    html_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            content_disposition = str(part.get_content_disposition() or "").lower()
            if content_disposition == "attachment":
                continue
            ctype = part.get_content_type()
            try:
                payload = part.get_content()
            except Exception:
                raw_payload = part.get_payload(decode=True) or b""
                payload = raw_payload.decode("utf-8", errors="replace")
            if not isinstance(payload, str):
                continue
            if ctype == "text/plain":
                plain_parts.append(payload)
            elif ctype == "text/html":
                html_parts.append(payload)
    else:
        ctype = msg.get_content_type()
        try:
            payload = msg.get_content()
        except Exception:
            raw_payload = msg.get_payload(decode=True) or b""
            payload = raw_payload.decode("utf-8", errors="replace")
        if isinstance(payload, str):
            if ctype == "text/html":
                html_parts.append(payload)
            else:
                plain_parts.append(payload)

    body_html = "\n".join(html_parts)
    html_text = ""
    html_urls: list[str] = []
    anchors: list[AnchorLink] = []
    if body_html:
        html_text, html_urls, anchors = _extract_from_html(body_html)

    body_text = "\n".join(plain_parts).strip() or html_text.strip()
    regex_urls = [_clean_url(u) for u in URL_REGEX.findall(body_text + "\n" + body_html)]

    seen: set[str] = set()
    unique_urls: list[str] = []
    for u in html_urls + regex_urls:
        if u and u not in seen:
            seen.add(u)
            unique_urls.append(u)

    sender_domain = _extract_domain_from_address(sender)
    reply_to_domain = _extract_domain_from_address(reply_to)
    header_signals, header_score = _compute_header_signals(
        sender_domain=sender_domain,
        reply_to_domain=reply_to_domain,
        return_path=return_path,
        auth_results=auth_results,
        anchors=anchors,
    )

    return ParsedEmail(
        subject=subject,
        sender=sender,
        sender_domain=sender_domain,
        reply_to=reply_to,
        reply_to_domain=reply_to_domain,
        return_path=return_path,
        auth_results=auth_results,
        body_text=body_text,
        body_html=body_html,
        urls=unique_urls,
        anchors=anchors,
        header_signals=header_signals,
        header_risk_score=header_score,
    )


def parse_raw_input(
    subject: str = "",
    body: str = "",
    sender: str = "",
    reply_to: str = "",
    explicit_urls: list[str] | None = None,
) -> ParsedEmail:
    """Construit un ParsedEmail à partir d'une saisie texte + URL (sans fichier .eml)."""
    body_text = body
    html_urls: list[str] = []
    anchors: list[AnchorLink] = []
    if "<html" in body.lower() or "<a " in body.lower():
        extracted_text, html_urls, anchors = _extract_from_html(body)
        if extracted_text:
            body_text = extracted_text

    regex_urls = [_clean_url(u) for u in URL_REGEX.findall(body)]
    extra = [_clean_url(u) for u in (explicit_urls or []) if u and u.strip()]

    seen: set[str] = set()
    unique_urls: list[str] = []
    for u in extra + html_urls + regex_urls:
        if u and u not in seen:
            seen.add(u)
            unique_urls.append(u)

    sender_domain = _extract_domain_from_address(sender)
    reply_to_domain = _extract_domain_from_address(reply_to)
    header_signals, header_score = _compute_header_signals(
        sender_domain=sender_domain,
        reply_to_domain=reply_to_domain,
        return_path="",
        auth_results="",
        anchors=anchors,
    )

    return ParsedEmail(
        subject=subject,
        sender=sender,
        sender_domain=sender_domain,
        reply_to=reply_to,
        reply_to_domain=reply_to_domain,
        return_path="",
        auth_results="",
        body_text=body_text,
        body_html=body if "<html" in body.lower() else "",
        urls=unique_urls,
        anchors=anchors,
        header_signals=header_signals,
        header_risk_score=header_score,
    )
