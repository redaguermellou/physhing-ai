"""Entraînement, évaluation comparative (Baseline vs Ablation) et analyse d'erreurs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from phishfusion.config import EVAL_RESULTS_PATH, MODELS_DIR, PROCESSED_DATA_DIR
from phishfusion.email_parser import parse_raw_input
from phishfusion.models.baseline import BASELINE_MODEL_PATH, BaselinePhishingModel
from phishfusion.models.fusion import fuse_scores
from phishfusion.models.text_model import TextPhishingModel
from phishfusion.models.url_model import URL_MODEL_PATH, URLPhishingModel


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / max(fp + tn, 1)
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "phishing_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fpr": round(float(fpr), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def main() -> None:
    if not (PROCESSED_DATA_DIR / "emails_train.csv").exists():
        raise FileNotFoundError("Exécutez d'abord `python scripts/prepare_data.py`.")

    train_emails = pd.read_csv(PROCESSED_DATA_DIR / "emails_train.csv")
    test_emails = pd.read_csv(PROCESSED_DATA_DIR / "emails_test.csv")
    train_urls = pd.read_csv(PROCESSED_DATA_DIR / "urls_train.csv")
    test_urls = pd.read_csv(PROCESSED_DATA_DIR / "urls_test.csv")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Baseline : TF-IDF + Régression Logistique
    train_texts = (train_emails["subject"].fillna("") + "\n" + train_emails["body"].fillna("")).tolist()
    test_texts = (test_emails["subject"].fillna("") + "\n" + test_emails["body"].fillna("")).tolist()
    y_train_email = train_emails["label"].to_numpy()
    y_test_email = test_emails["label"].to_numpy()

    baseline = BaselinePhishingModel().fit(train_texts, y_train_email)
    baseline.save(BASELINE_MODEL_PATH)
    baseline_probs = baseline.predict_proba(test_texts)

    # 2. Modèle URL : XGBoost
    url_model = URLPhishingModel().fit(train_urls["url"].tolist(), train_urls["label"].tolist())
    url_model.save(URL_MODEL_PATH)

    # Évaluation URL seule sur les emails de test
    test_email_urls = test_emails["url"].fillna("").tolist()
    url_only_probs = np.array(
        [url_model.score_email_urls([u] if u else [])[0] for u in test_email_urls],
        dtype=np.float32,
    )

    # 3. Modèle Texte (DistilBERT checkpoint si tokenizer dispo, sinon repli TF-IDF+LR)
    text_model = TextPhishingModel()
    text_only_probs = text_model.predict_proba(test_texts)

    # 4. Scores d'en-têtes & Fusion multimodale
    header_scores = np.array(
        [
            parse_raw_input(
                subject=str(row["subject"]),
                body=str(row["body"]),
                sender=str(row["sender"]),
                reply_to=str(row["reply_to"]),
                explicit_urls=[str(row["url"])] if pd.notna(row["url"]) else [],
            ).header_risk_score
            for _, row in test_emails.iterrows()
        ],
        dtype=np.float32,
    )

    fusion_probs = np.array(
        [
            fuse_scores(
                text_score=float(t_s),
                url_score=float(u_s),
                header_score=float(h_s),
                has_urls=bool(u_raw),
            )
            for t_s, u_s, h_s, u_raw in zip(text_only_probs, url_only_probs, header_scores, test_email_urls)
        ],
        dtype=np.float32,
    )

    # Métriques comparatives & ablation
    results_models = {
        "baseline_tfidf_lr": compute_metrics(y_test_email, baseline_probs),
        f"text_only ({text_model.backend})": compute_metrics(y_test_email, text_only_probs),
        "url_only (xgboost)": compute_metrics(y_test_email, url_only_probs),
        "phishfusion_multimodal": compute_metrics(y_test_email, fusion_probs),
    }

    # Analyse d'erreurs sur la fusion (seuil 0.50)
    y_pred_fusion = (fusion_probs >= 0.50).astype(int)
    error_examples: list[dict[str, object]] = []
    fp_count = 0
    fn_count = 0
    for idx, (yt, yp, prob) in enumerate(zip(y_test_email, y_pred_fusion, fusion_probs)):
        if yt != yp:
            err_type = "FP" if yp == 1 else "FN"
            if err_type == "FP":
                fp_count += 1
            else:
                fn_count += 1
            error_examples.append(
                {
                    "id": str(test_emails.iloc[idx]["id"]),
                    "category": str(test_emails.iloc[idx]["category"]),
                    "error_type": err_type,
                    "fusion_prob": round(float(prob), 4),
                    "subject": str(test_emails.iloc[idx]["subject"]),
                }
            )

    eval_payload = {
        "dataset_summary": {
            "emails_train": int(len(train_emails)),
            "emails_test": int(len(test_emails)),
            "urls_train": int(len(train_urls)),
            "urls_test": int(len(test_urls)),
        },
        "models": results_models,
        "url_top_features": dict(list(url_model.feature_importances().items())[:8]),
        "error_analysis": {
            "false_positives_count": fp_count,
            "false_negatives_count": fn_count,
            "examples": error_examples[:10],
        },
    }

    EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_RESULTS_PATH.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Résultats d'évaluation (jeu de test séparé) ===")
    for name, m in results_models.items():
        print(
            f"- {name:30s} | Macro-F1={m['macro_f1']:.4f} | "
            f"Recall={m['phishing_recall']:.4f} | FPR={m['fpr']:.4f} | PR-AUC={m['pr_auc']:.4f}"
        )


if __name__ == "__main__":
    main()
