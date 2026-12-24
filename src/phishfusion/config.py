"""Configuration centrale de PhishFusion AI."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DATA_DIR = DATA_DIR / "samples"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"
AUDIT_LOG_PATH = LOGS_DIR / "audit.jsonl"
EVAL_RESULTS_PATH = ARTIFACTS_DIR / "eval_results.json"

# Checkpoint DistilBERT existant à la racine du dépôt (si présent)
DISTILBERT_CHECKPOINT_DIR = ROOT_DIR

# Seuils de décision sur le score de risque fusionné [0, 1]
THRESHOLD_SUSPICIOUS = 0.40
THRESHOLD_PHISHING = 0.65

# Poids par défaut pour la fusion tardive (ajustés/calibrés lors de l'entraînement)
DEFAULT_FUSION_WEIGHTS = {
    "text_score": 0.45,
    "url_score": 0.40,
    "header_score": 0.15,
}
