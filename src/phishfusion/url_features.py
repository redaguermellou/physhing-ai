"""Extraction de caractéristiques lexicales et structurelles d'URL (sans visite réseau).

Compatible avec le schéma d'analyse statique inspiré d'ISCX-URL2016.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import tldextract

_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

SUSPICIOUS_TLDS = {
    "xyz", "top", "club", "info", "ru", "tk", "ml", "ga", "cf", "gq",
    "work", "click", "link", "support", "online", "site", "icu", "buzz",
}

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly",
}

BRAND_KEYWORDS = {
    "paypal", "microsoft", "office365", "apple", "icloud", "amazon", "google",
    "netflix", "dhl", "fedex", "laposte", "impots", "ameli", "bnp", "orange",
}

ACTION_KEYWORDS = {
    "login", "signin", "verify", "update", "secure", "account", "confirm",
    "password", "billing", "suspend", "unlock", "webscr", "mfa", "token",
}

IPV4_PATTERN = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

URL_FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_at",
    "num_digits",
    "digit_ratio",
    "is_https",
    "has_ip_host",
    "has_punycode",
    "suspicious_tld",
    "is_shortener",
    "subdomain_depth",
    "brand_keyword_count",
    "action_keyword_count",
    "hostname_entropy",
]


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_url_feature_dict(url: str) -> dict[str, float]:
    """Extrait un dictionnaire de features lexicales/structurelles d'une URL."""
    normalized = url.strip()
    if not normalized.lower().startswith(("http://", "https://")):
        normalized = "http://" + normalized

    parsed = urlparse(normalized)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""

    ext = _TLD_EXTRACTOR(hostname)
    registered_domain = f"{ext.domain}.{ext.suffix}".lower() if ext.suffix else ext.domain.lower()
    subdomain_depth = len([s for s in ext.subdomain.split(".") if s]) if ext.subdomain else 0

    url_len = len(normalized)
    num_digits = sum(ch.isdigit() for ch in normalized)
    lower_url = normalized.lower()

    return {
        "url_length": float(url_len),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "num_dots": float(hostname.count(".")),
        "num_hyphens": float(hostname.count("-")),
        "num_underscores": float(normalized.count("_")),
        "num_slashes": float(path.count("/")),
        "num_at": float(normalized.count("@")),
        "num_digits": float(num_digits),
        "digit_ratio": float(num_digits / max(url_len, 1)),
        "is_https": 1.0 if parsed.scheme.lower() == "https" else 0.0,
        "has_ip_host": 1.0 if IPV4_PATTERN.match(hostname) else 0.0,
        "has_punycode": 1.0 if "xn--" in hostname else 0.0,
        "suspicious_tld": 1.0 if ext.suffix.lower() in SUSPICIOUS_TLDS else 0.0,
        "is_shortener": 1.0 if registered_domain in URL_SHORTENERS else 0.0,
        "subdomain_depth": float(subdomain_depth),
        "brand_keyword_count": float(sum(1 for kw in BRAND_KEYWORDS if kw in lower_url)),
        "action_keyword_count": float(sum(1 for kw in ACTION_KEYWORDS if kw in lower_url)),
        "hostname_entropy": float(_shannon_entropy(hostname)),
    }


def extract_url_feature_vector(url: str) -> np.ndarray:
    """Retourne le vecteur ordonné correspondant à URL_FEATURE_NAMES."""
    feats = extract_url_feature_dict(url)
    return np.array([feats[name] for name in URL_FEATURE_NAMES], dtype=np.float32)


def extract_url_signals(url: str) -> list[str]:
    """Génère des indices explicables lisibles par un humain pour une URL donnée."""
    feats = extract_url_feature_dict(url)
    signals: list[str] = []

    if feats["has_ip_host"] == 1.0:
        signals.append(f"URL utilise une adresse IP directe au lieu d'un nom de domaine : {url}")
    if feats["has_punycode"] == 1.0:
        signals.append(f"URL contient du Punycode (xn--), risque d'attaque homographe : {url}")
    if feats["num_at"] > 0:
        signals.append(f"URL contient '@' (redirection trompeuse possible) : {url}")
    if feats["is_https"] == 0.0:
        signals.append(f"URL non chiffrée (HTTP sans TLS) : {url}")
    if feats["suspicious_tld"] == 1.0:
        signals.append(f"Extension de domaine (TLD) fréquemment associée au phishing : {url}")
    if feats["is_shortener"] == 1.0:
        signals.append(f"URL raccourcie masquant la destination finale : {url}")
    if feats["brand_keyword_count"] > 0 and feats["action_keyword_count"] > 0:
        signals.append(
            f"Combinaison marque + action sensible dans l'URL (ex. login/verify) : {url}"
        )
    if feats["subdomain_depth"] >= 3 or feats["num_hyphens"] >= 3:
        signals.append(f"Structure de domaine complexe (sous-domaines/tirets multiples) : {url}")
    if feats["url_length"] > 90:
        signals.append(f"URL anormalement longue ({int(feats['url_length'])} caractères) : {url}")

    return signals
