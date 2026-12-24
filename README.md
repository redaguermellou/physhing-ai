# PhishFusion AI — Détection Multimodale & Explicable de Phishing

> **Module** : Intelligence Artificielle pour la Cybersécurité (Projet 03)  
> **Principe clé** : Fusionner l'analyse sémantique du texte (`DistilBERT` / `TF-IDF+LR`), l'analyse lexicale/structurelle des URL (`XGBoost` via `tldextract`) et la cohérence des en-têtes/HTML (`BeautifulSoup`) **sans jamais visiter ni exécuter les URL**.

---

## 1. Architecture du dépôt

```text
├── config.json / model.safetensors   # Checkpoint DistilBERT local (si présent)
├── requirements.txt                  # Dépendances Python reproductibles
├── data/
│   ├── samples/                      # Emails .eml de démonstration (légitime, spam, phishing)
│   └── processed/                    # Jeu train/test généré sans data leakage
├── scripts/
│   ├── prepare_data.py               # Construction du dataset & partition GroupShuffleSplit
│   └── train_and_eval.py             # Entraînement + ablation (Baseline / Texte / URL / Fusion)
├── src/phishfusion/
│   ├── config.py                     # Chemins, seuils et poids de fusion
│   ├── email_parser.py               # Parseur .eml / texte + extraction passive des URL
│   ├── url_features.py               # 20 features lexicales/structurelles (sans requête réseau)
│   ├── audit.py                      # Journal d'audit JSONL + export rapport Markdown
│   ├── api.py                        # API REST FastAPI
│   ├── ui.py                         # Interface de démonstration Streamlit
│   └── models/
│       ├── baseline.py               # Baseline : TF-IDF + Régression Logistique
│       ├── text_model.py             # Branche Texte : DistilBERT (avec repli TF-IDF+LR)
│       ├── url_model.py              # Branche URL : XGBoost
│       └── fusion.py                 # Fusion tardive + génération d'explications & conseils
└── tests/                            # Suite de tests unitaires et d'intégration (pytest)
```

---

## 2. Installation reproductible

```powershell
# 1. Créer et activer un environnement virtuel (recommandé)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Installer les dépendances
pip install -r requirements.txt
```

---

## 3. Préparation des données & Évaluation IA

```powershell
# 1. Préparer les jeux train/test (partition par groupe de domaine pour éviter le data leakage)
python scripts/prepare_data.py

# (Optionnel) Intégrer un CSV ISCX-URL2016 local :
# python scripts/prepare_data.py --iscx-csv data/raw/iscx_url2016.csv

# 2. Entraîner les modèles, exécuter l'étude d'ablation et sauvegarder artifacts/eval_results.json
python scripts/train_and_eval.py
```

Métriques calculées sur le jeu de test séparé :
- **Macro-F1**
- **Recall phishing**
- **FPR (False Positive Rate)**
- **PR-AUC (Precision-Recall AUC)**
- Comparaison **Baseline (`TF-IDF + LR`)** vs **Texte seul** vs **URL seule (`XGBoost`)** vs **Fusion multimodale**, avec analyse des faux positifs / faux négatifs.

---

## 4. Lancement du produit (API + Interface)

### Interface Streamlit (recommandée pour la démonstration)
```powershell
streamlit run src/phishfusion/ui.py
```

### API REST FastAPI
```powershell
$env:PYTHONPATH = "src"
uvicorn phishfusion.api:app --host 127.0.0.1 --port 8000
```
Endpoints disponibles :
- `GET /health`
- `POST /analyze/text`
- `POST /analyze/eml`
- `POST /report`
- `GET /audit/logs`

Toutes les décisions sont tracées dans `logs/audit.jsonl`.

---

## 5. Exécution des tests

```powershell
pytest -v
```
