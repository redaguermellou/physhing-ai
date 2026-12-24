"""Modèle Baseline : TF-IDF + Régression Logistique sur le texte de l'email."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from phishfusion.config import MODELS_DIR

BASELINE_MODEL_PATH = MODELS_DIR / "baseline_tfidf_lr.joblib"


def build_baseline_pipeline() -> Pipeline:
    """Construit le pipeline TF-IDF + Régression Logistique."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


class BaselinePhishingModel:
    """Enveloppe d'inférence et d'entraînement pour la baseline TF-IDF + LR."""

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self.pipeline = pipeline or build_baseline_pipeline()

    def fit(self, texts: Iterable[str], labels: Iterable[int]) -> "BaselinePhishingModel":
        self.pipeline.fit(list(texts), list(labels))
        return self

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        probs = self.pipeline.predict_proba(list(texts))
        return probs[:, 1]

    def predict_one(self, text: str) -> float:
        if not text.strip():
            return 0.0
        return float(self.predict_proba([text])[0])

    def top_contributing_terms(self, text: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Retourne les termes TF-IDF qui contribuent le plus au score phishing."""
        if not text.strip():
            return []
        vectorizer: TfidfVectorizer = self.pipeline.named_steps["tfidf"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        vec = vectorizer.transform([text])
        feature_names = vectorizer.get_feature_names_out()
        coefs = clf.coef_[0]
        contributions = vec.toarray()[0] * coefs
        positive_idx = np.where(contributions > 0)[0]
        if len(positive_idx) == 0:
            return []
        sorted_idx = positive_idx[np.argsort(contributions[positive_idx])[::-1][:top_k]]
        return [(str(feature_names[i]), float(contributions[i])) for i in sorted_idx]

    def save(self, path: Path = BASELINE_MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)
        return path

    @classmethod
    def load(cls, path: Path = BASELINE_MODEL_PATH) -> "BaselinePhishingModel":
        pipeline = joblib.load(path)
        return cls(pipeline=pipeline)
