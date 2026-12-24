# Plan de Présentation (15 à 20 slides) & Script de Démonstration (7 min)

## Structure des slides (17 slides recommandées)

1. **Titre** — PhishFusion AI : Analyseur multimodal et explicable d'emails de phishing (noms du binôme, module IA & Cybersécurité).
2. **Introduction & Contexte** — Pourquoi le phishing reste le vecteur d'attaque initial n°1 (ingénierie sociale + usurpation de marque).
3. **Problématique** — Limites des filtres mono-modaux (texte seul contourné, URL seule aveugle au contexte, confusion fréquente entre spam commercial et phishing).
4. **Objectifs & Contraintes de sécurité** — Analyse passive (aucune URL visitée), explicabilité des preuves, traçabilité (logs d'audit).
5. **Données & Schéma** — ISCX-URL2016 + corpus emails labo (`legitimate`, `spam_benign`, `phishing`).
6. **Prévention du Data Leakage** — Partition `GroupShuffleSplit` par domaine/template (70% train / 30% test).
7. **Solution proposée : Architecture PhishFusion AI** — Schéma du pipeline : Parseur `.eml` → Branche Texte + Branche URL + Cohérence En-têtes/HTML → Fusion → Explication.
8. **Extraction passive (Parseur & Features URL)** — `email`, `BeautifulSoup` (détection lien affiché ≠ `href`), `tldextract` (20 features lexicales/structurelles).
9. **Modèles évalués** — Baseline (`TF-IDF + Régression Logistique`), Texte (`DistilBERT`), URL (`XGBoost`), Fusion tardive.
10. **Réalisation technique & Configuration** — Stack Python (`FastAPI`, `Streamlit`, `scikit-learn`, `Transformers`, `XGBoost`), journalisation `audit.jsonl`, tests `pytest`.
11. **Résultats quantitatifs & Ablation** — Tableau comparatif (Macro-F1, Recall phishing, FPR, PR-AUC) : Baseline vs Texte seul vs URL seule vs Fusion.
12. **Explication des prédictions** — Exemples concrets de signaux extraits (mots-clés d'urgence, domaine `Reply-To` divergent, IP/Punycode, TLD suspect).
13. **Analyse des erreurs** — Étude des faux positifs (spam promotionnel agressif) et faux négatifs (phishing sans URL ou formulation neutre).
14. **Limitations** — Dépendance au jeu d'entraînement, attaques par QR code / pièces jointes images non analysées, obfuscation avancée.
15. **Perspectives & Améliorations** — OCR sur images/QR codes, intégration DMARC temps réel (DNS passif), calibration dynamique des seuils.
16. **Conclusion** — Apport de la fusion multimodale explicable et rigueur méthodologique.
17. **Démonstration en direct (7 minutes)** — Scénario sur entrées nouvelles non vues à l'entraînement.

---

## Script de Démonstration (7 minutes)

1. **(1 min)** Lancer l'interface Streamlit (`streamlit run src/phishfusion/ui.py`) et présenter les 3 onglets.
2. **(1 min 30)** **Cas 1 — Email légitime** (`legit_invoice.eml`) : montrer le verdict `LEGITIMATE`, score faible, cohérence `From == Reply-To`, URL HTTPS légitime.
3. **(1 min 30)** **Cas 2 — Spam commercial non-phishing** (`spam_promo_non_phishing.eml`) : montrer que le système distingue bien le spam marketing du phishing (`label = 0`).
4. **(2 min)** **Cas 3 — Email de phishing nouveau** (saisie texte + URL nouvelle non vue à l'entraînement, ou `.eml` préparé pour la soutenance) : montrer le verdict `PHISHING`, les scores Texte / URL / Fusion, les signaux précis (ex. lien HTML trompeur, IP/TLD suspect, urgence MFA) et les conseils de vérification.
5. **(1 min)** Montrer le **téléchargement du rapport Markdown** et l'onglet **Journal d'audit (`logs/audit.jsonl`)** + l'onglet **Évaluation & Ablation**.
