# Trame du Rapport Final (8 à 12 pages hors annexes)

## 1. Introduction (≈ 1 page)
- Contexte de la menace phishing et enjeux pour les utilisateurs / SOC.
- Objectif de PhishFusion AI : détection multimodale et explicable sans visite active des liens.

## 2. État de l'art et Données (≈ 1,5 page)
- Approches classiques (listes noires, TF-IDF) vs NLP (`DistilBERT`) vs features URL (`XGBoost`).
- Présentation des données : ISCX-URL2016 (source, licence) et corpus d'emails étiquetés.
- Distinction explicite **Spam vs Phishing** et protocole de partition `GroupShuffleSplit` anti-leakage.

## 3. Architecture et Conception (≈ 2 pages)
- Pipeline complet : Parseur `.eml` (`BeautifulSoup`, `email`), extraction passive d'URL (`tldextract`), cohérence des en-têtes (`From`, `Reply-To`, `Authentication-Results`, ancres HTML).
- Description des 20 features URL et des modèles (Baseline, DistilBERT, XGBoost, Fusion).
- Interface produit (`FastAPI`, `Streamlit`) et traçabilité (`logs/audit.jsonl`).

## 4. Protocole Expérimental et Évaluation (≈ 2,5 pages)
- Métriques retenues : **Macro-F1**, **Recall phishing**, **FPR**, **PR-AUC**.
- Tableau comparatif **Baseline vs Texte seul vs URL seule vs Fusion** (étude d'ablation).
- Analyse détaillée des erreurs (faux positifs sur spam commercial, faux négatifs).

## 5. Limites, Sécurité et Perspectives (≈ 1 page)
- Limites identifiées (absence d'OCR pour QR codes/images, périmètre labo).
- Garanties de sécurité (zéro requête HTTP/DNS vers des cibles tierces).

## 6. Conclusion et Répartition des Contributions (≈ 1 page)
- Bilan technique et méthodologique.
- **Tableau de répartition des contributions du binôme** :

| Membre du binôme | Contributions principales |
|---|---|
| Étudiant A | Préparation des données, parseur `.eml` / `BeautifulSoup`, extraction features URL (`tldextract`), modèle URL `XGBoost`, tests unitaires |
| Étudiant B | Baseline `TF-IDF + LR`, modèle Texte `DistilBERT`, moteur de fusion & explicabilité, API `FastAPI`, interface `Streamlit`, logs d'audit, rapport |
