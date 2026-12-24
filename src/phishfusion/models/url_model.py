"""Modèle URL : XGBoost sur les caractéristiques lexicales et structurelles (sans visite)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from xgboost import XGBClassifier

from phishfusion.config import MODELS_DIR
from phishfusion.url_features import URL_FEATURE_NAMES, extract_url_feature_vector

URL_MODEL_PATH = MODELS_DIR / "url_xgboost.joblib"


class URLPhishingModel:
    """Classificateur XGBoost pour évaluer le risque d'une liste d'URL."""

    def __init__(self, clf: XGBClassifier | None = None) -> None:
        self.clf = clf or XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )

    def fit(self, urls: Iterable[str], labels: Iterable[int]) -> "URLPhishingModel":
        X = np.vstack([extract_url_feature_vector(u) for u in urls])
        y = np.array(list(labels), dtype=np.int32)
        self.clf.fit(X, y)
        return self

    def predict_proba(self, urls: Iterable[str]) -> np.ndarray:
        url_list = list(urls)
        if not url_list:
            return np.array([], dtype=np.float32)
        X = np.vstack([extract_url_feature_vector(u) for u in url_list])
        return self.clf.predict_proba(X)[:, 1].astype(np.float32)

    def score_email_urls(self, urls: list[str]) -> tuple[float, list[dict[str, float | str]]]:
        """Agrège les scores des URL d'un email (max pour capturer le lien le plus risqué)."""
        if not urls:
            return 0.0, []
        probs = self.predict_proba(urls)
        details = [
            {"url": url, "score": round(float(prob), 4)}
            for url, prob in zip(urls, probs)
        ]
        details.sort(key=lambda d: float(d["score"]), reverse=True)
        return float(np.max(probs)), details

    def feature_importances(self) -> dict[str, float]:
        if not hasattr(self.clf, "feature_importances_"):
            return {}
        return {
            name: round(float(imp), 4)
            for name, imp in sorted(
                zip(URL_FEATURE_NAMES, self.clf.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
        }

    def save(self, path: Path = URL_MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.clf, path)
        return path

    @classmethod
    def load(cls, path: Path = URL_MODEL_PATH) -> "URLPhishingModel":
        clf = joblib.load(path)
        return cls(clf=clf)
