# Documentation des Données — PhishFusion AI

## 1. Sources et Licences

1. **ISCX-URL2016 (UNB Canadian Institute for Cybersecurity)**
   - **Lien** : https://www.unb.ca/cic/datasets/url-2016.html
   - **Usage / Licence** : Jeu de données académique public destiné à la recherche et à l'enseignement en cybersécurité (citation de l'UNB CIC requise).
   - **Rôle dans PhishFusion AI** : Entraînement et validation de la branche **URL (`XGBoost`)** sur des caractéristiques lexicales et structurelles (aucune URL n'est visitée).

2. **Corpus Emails de Laboratoire (Légitimes / Spam non-phishing / Phishing)**
   - **Origine** : Échantillons fictifs de laboratoire générés localement par `scripts/prepare_data.py` et fichiers `.eml` dans `data/samples/`.
   - **Sécurité & Conformité** : Aucune donnée personnelle réelle, aucun scan ni requête réseau vers des cibles tierces.
   - **Distinction Spam vs Phishing** : Les courriels commerciaux légitimes ou promotionnels (`category = spam_benign`) sont explicitement étiquetés `label = 0` afin que le modèle n'assimile pas tout spam marketing à du phishing (`label = 1`).

---

## 2. Schéma des données

### `emails_train.csv` / `emails_test.csv`
| Colonne | Type | Description |
|---|---|---|
| `id` | `str` | Identifiant unique de l'échantillon |
| `sender` | `str` | Adresse d'expéditeur (`From`) |
| `reply_to` | `str` | Adresse de réponse (`Reply-To`) |
| `subject` | `str` | Objet de l'email |
| `body` | `str` | Corps textuel de l'email |
| `url` | `str` | URL associée à l'email |
| `category` | `str` | `legitimate`, `spam_benign` ou `phishing` |
| `label` | `int` | `0` (non-phishing) ou `1` (phishing) |
| `group` | `str` | Clé de regroupement par domaine/template pour la partition |

### `urls_train.csv` / `urls_test.csv`
| Colonne | Type | Description |
|---|---|---|
| `url` | `str` | URL brute |
| `label` | `int` | `0` (bénigne) ou `1` (phishing) |
| `group` | `str` | Clé de regroupement par domaine |

---

## 3. Méthode de partition Train / Test (Anti-Leakage)

- **Méthode** : `GroupShuffleSplit(test_size=0.30, random_state=42)` sur la colonne `group`.
- **Justification** : Un découpage aléatoire simple (`train_test_split`) placerait des variantes d'un même domaine ou template dans le train et dans le test, gonflant artificiellement les métriques (*data leakage*). Le split par groupe garantit que les domaines évalués en test n'ont jamais été vus à l'entraînement.
