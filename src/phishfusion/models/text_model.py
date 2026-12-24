"""Modèle Texte : DistilBERT (checkpoint local) avec repli TF-IDF+LR si tokenizer indisponible."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from phishfusion.config import DISTILBERT_CHECKPOINT_DIR, MODELS_DIR
from phishfusion.models.baseline import BASELINE_MODEL_PATH, BaselinePhishingModel


class TextPhishingModel:
    """Prédicteur de phishing sur le texte de l'email.

    Charge le checkpoint DistilBERT local (`config.json` + `model.safetensors`) si le
    tokenizer `distilbert-base-uncased` est disponible. Sinon, bascule proprement sur
    le modèle TF-IDF + Régression Logistique calibré.
    """

    def __init__(
        self,
        checkpoint_dir: Path = DISTILBERT_CHECKPOINT_DIR,
        fallback_path: Path = BASELINE_MODEL_PATH,
        prefer_distilbert: bool = True,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.fallback_path = fallback_path
        self.backend = "uninitialized"
        self._model = None
        self._tokenizer = None
        self._fallback: BaselinePhishingModel | None = None

        if prefer_distilbert and (checkpoint_dir / "model.safetensors").exists():
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tokenizer_source = (
                    str(checkpoint_dir)
                    if (checkpoint_dir / "vocab.txt").exists()
                    else "distilbert-base-uncased"
                )
                self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
                self._model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir))
                self._model.eval()
                self.backend = "distilbert"
            except Exception:
                self._model = None
                self._tokenizer = None

        if self.backend != "distilbert" and fallback_path.exists():
            self._fallback = BaselinePhishingModel.load(fallback_path)
            self.backend = "tfidf_fallback"

    def is_ready(self) -> bool:
        return self.backend in {"distilbert", "tfidf_fallback"}

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.array([], dtype=np.float32)

        if self.backend == "distilbert" and self._model is not None and self._tokenizer is not None:
            encoded = self._tokenizer(
                text_list,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            with torch.no_grad():
                outputs = self._model(**encoded)
                probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
            return probs.astype(np.float32)

        if self._fallback is not None:
            return self._fallback.predict_proba(text_list).astype(np.float32)

        raise RuntimeError(
            "Aucun modèle texte disponible. Exécutez `python scripts/train_and_eval.py`."
        )

    def predict_one(self, text: str) -> float:
        if not text.strip():
            return 0.0
        return float(self.predict_proba([text])[0])

    def explain_terms(self, text: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Fournit des termes lexicaux explicatifs (via le modèle de repli s'il est chargé)."""
        if self._fallback is None and self.fallback_path.exists():
            self._fallback = BaselinePhishingModel.load(self.fallback_path)
        if self._fallback is not None:
            return self._fallback.top_contributing_terms(text, top_k=top_k)
        return []
