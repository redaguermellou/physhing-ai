"""Préparation des données et partition train/test sans data leakage.

Génère un jeu de données synthétique/labo explicitement étiqueté distinguant :
- légitime (label=0, category='legitimate')
- spam commercial non-phishing (label=0, category='spam_benign')
- phishing (label=1, category='phishing')

La partition train/test est effectuée par groupe de domaine/template (GroupShuffleSplit)
afin d'éviter toute fuite de données entre entraînement et évaluation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from phishfusion.config import PROCESSED_DATA_DIR


def build_lab_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construit le corpus Email + URL avec étiquettes explicites et groupes disjoints."""
    email_rows: list[dict[str, object]] = []
    url_rows: list[dict[str, object]] = []

    legit_templates = [
        ("facturation@acme-cloud.com", "acme-cloud.com", "Votre facture mensuelle #4821",
         "Bonjour, veuillez trouver votre facture mensuelle disponible dans votre espace client habituel.",
         "https://billing.acme-cloud.com/invoices/4821"),
        ("rh@universite-paris.fr", "universite-paris.fr", "Planning des soutenances de décembre",
         "Bonjour à tous, le planning des soutenances du module IA et Cybersécurité est publié sur l'intranet.",
         "https://intranet.universite-paris.fr/planning/2026"),
        ("notifications@github.com", "github.com", "[GitHub] Pull request #42 merged",
         "Your pull request on phishfusion-ai was merged into main by your teammate.",
         "https://github.com/org/phishfusion-ai/pull/42"),
        ("noreply@gitlab.inria.fr", "gitlab.inria.fr", "Pipeline #918 passed",
         "All unit tests and linting checks passed for commit a1b2c3d.",
         "https://gitlab.inria.fr/sec/project/-/pipelines/918"),
        ("support@ovhcloud.com", "ovhcloud.com", "Confirmation de renouvellement DNS",
         "Votre zone DNS a été mise à jour conformément à votre demande dans l'espace client.",
         "https://www.ovhcloud.com/fr/domains/"),
        ("equipe@bibliotheque-univ.fr", "bibliotheque-univ.fr", "Rappel de retour de document",
         "Merci de rapporter l'ouvrage emprunté avant vendredi à l'accueil de la bibliothèque.",
         "https://catalogue.bibliotheque-univ.fr/compte"),
        ("info@sncf-connect.com", "sncf-connect.com", "Votre billet TGV INOUI",
         "Retrouvez votre e-billet et les horaires de votre trajet Paris-Lyon.",
         "https://www.sncf-connect.com/app/orders"),
        ("alerte@meteofrance.fr", "meteofrance.fr", "Bulletin de vigilance hebdomadaire",
         "Consultez les prévisions météorologiques détaillées pour votre département.",
         "https://vigilance.meteofrance.fr/fr"),
    ]

    spam_benign_templates = [
        ("offres@promo-vacances-club.fr", "promo-vacances-club.fr", "Derniers jours : -40% sur vos séjours d'hiver !",
         "Profitez de nos réductions exceptionnelles avant dimanche minuit. Pour vous désabonner, cliquez en bas.",
         "https://www.promo-vacances-club.fr/offres/hiver2026"),
        ("newsletter@electro-dealz.com", "electro-dealz.com", "Vente flash high-tech jusqu'à -50%",
         "Découvrez nos promotions sur les écouteurs et écrans 4K cette semaine uniquement.",
         "https://shop.electro-dealz.com/flash-sale"),
        ("marketing@fitness-plus.eu", "fitness-plus.eu", "Offre spéciale rentrée : 2 mois offerts",
         "Rejoignez nos salles partenaires sans frais d'inscription. Offre commerciale réservée aux abonnés.",
         "https://www.fitness-plus.eu/abonnement/promo"),
        ("news@librairie-online.fr", "librairie-online.fr", "Nouveautés cybersécurité et IA en promotion",
         "Livraison gratuite dès 25 euros d'achat sur notre sélection d'ouvrages techniques.",
         "https://www.librairie-online.fr/catalogue/cyber"),
    ]

    phishing_templates = [
        ("security@micros0ft-support.xyz", "micros0ft-support.xyz",
         "URGENT : Votre compte Microsoft 365 sera suspendu sous 24 heures",
         "Activité suspecte détectée. Veuillez vérifier votre mot de passe et valider votre code MFA immédiatement pour éviter le blocage.",
         "http://login-microsoft-verify.micros0ft-support.xyz/auth/mfa?token=991"),
        ("alerte@banque-securite-online.top", "banque-securite-online.top",
         "Action immédiate requise : carte bancaire bloquée",
         "Suite à un paiement non autorisé, confirmez vos identifiants bancaires et votre mot de passe sous 24 hours.",
         "http://192.168.10.45/bank/secure-login/verify.php"),
        ("service@paypa1-verification.club", "paypa1-verification.club",
         "Votre compte PayPal est limité — vérification requise",
         "Cliquez ici pour confirmer vos informations de facturation et débloquer votre compte immédiatement.",
         "http://paypal.com.account-update.paypa1-verification.club/webscr/login"),
        ("admin@impots-gouv-remboursement.info", "impots-gouv-remboursement.info",
         "Remboursement fiscal en attente : validez votre RIB",
         "Vous êtes éligible à un remboursement urgent. Saisissez vos identifiants et coordonnées bancaires.",
         "http://xn--impts-gouv-9fb.info/remboursement/confirm"),
        ("support@dhl-express-suivi.click", "dhl-express-suivi.click",
         "Colis bloqué en douane : frais impayés de 2,99 EUR",
         "Votre livraison est suspendue. Réglez la facture impayée via le lien ci-dessous pour débloquer le colis.",
         "https://bit.ly/dhl-verify-parcel-2026"),
        ("it-helpdesk@corp-sso-reset.online", "corp-sso-reset.online",
         "Expiration imminente de votre mot de passe SSO",
         "Votre mot de passe expire aujourd'hui. Connectez-vous pour conserver l'accès à votre messagerie et VPN.",
         "http://sso-login-update.corp-sso-reset.online/password/reset"),
        ("apple-id@icloud-verify-alert.icu", "icloud-verify-alert.icu",
         "Alerte sécurité Apple ID : connexion non reconnue",
         "Quelqu'un a tenté d'accéder à votre compte iCloud. Vérifiez vos identifiants immédiatement.",
         "http://apple-icloud-secure.icloud-verify-alert.icu/signin/unlock"),
        ("facture@orange-espace-client.buzz", "orange-espace-client.buzz",
         "Facture impayée : suspension de ligne programmée",
         "Votre prélèvement a échoué. Mettez à jour votre moyen de paiement urgent pour éviter la coupure.",
         "http://orange-billing-update.orange-espace-client.buzz/account/billing"),
    ]

    # Expansion contrôlée avec variations réalistes par groupe (sans fuite entre groupes)
    variants = [
        ("", ""),
        (" [Rappel]", " Merci de traiter ce message rapidement."),
        (" - Notification", " Ce message concerne votre dossier en cours."),
        (" (Ref #104)", " Veuillez consulter les détails ci-joint."),
    ]

    for idx, (sender, group_domain, subj, body, url) in enumerate(legit_templates):
        for v_i, (s_sfx, b_sfx) in enumerate(variants):
            email_rows.append(
                {
                    "id": f"legit_{idx}_{v_i}",
                    "sender": sender,
                    "reply_to": sender,
                    "subject": subj + s_sfx,
                    "body": body + b_sfx,
                    "url": url + (f"?v={v_i}" if v_i > 0 else ""),
                    "category": "legitimate",
                    "label": 0,
                    "group": f"legit_{group_domain}",
                }
            )
            url_rows.append({"url": url + (f"?v={v_i}" if v_i > 0 else ""), "label": 0, "group": f"legit_{group_domain}"})

    for idx, (sender, group_domain, subj, body, url) in enumerate(spam_benign_templates):
        for v_i, (s_sfx, b_sfx) in enumerate(variants):
            email_rows.append(
                {
                    "id": f"spam_{idx}_{v_i}",
                    "sender": sender,
                    "reply_to": sender,
                    "subject": subj + s_sfx,
                    "body": body + b_sfx,
                    "url": url + (f"?utm={v_i}" if v_i > 0 else ""),
                    "category": "spam_benign",
                    "label": 0,
                    "group": f"spam_{group_domain}",
                }
            )
            url_rows.append({"url": url + (f"?utm={v_i}" if v_i > 0 else ""), "label": 0, "group": f"spam_{group_domain}"})

    for idx, (sender, group_domain, subj, body, url) in enumerate(phishing_templates):
        for v_i, (s_sfx, b_sfx) in enumerate(variants):
            email_rows.append(
                {
                    "id": f"phish_{idx}_{v_i}",
                    "sender": sender,
                    "reply_to": f"collect@{group_domain}" if v_i % 2 == 0 else f"drop@external-collector-{idx}.xyz",
                    "subject": subj + s_sfx,
                    "body": body + b_sfx,
                    "url": url + (f"&id={v_i}" if "?" in url else f"?id={v_i}") if v_i > 0 else url,
                    "category": "phishing",
                    "label": 1,
                    "group": f"phish_{group_domain}",
                }
            )
            url_rows.append(
                {
                    "url": url + (f"&id={v_i}" if "?" in url else f"?id={v_i}") if v_i > 0 else url,
                    "label": 1,
                    "group": f"phish_{group_domain}",
                }
            )

    return pd.DataFrame(email_rows), pd.DataFrame(url_rows)


def split_by_group(df: pd.DataFrame, test_size: float = 0.30, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, df["label"], groups=df["group"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prépare les jeux de données train/test sans leakage.")
    parser.add_argument("--iscx-csv", type=Path, default=None, help="Chemin optionnel vers un CSV ISCX-URL2016.")
    args = parser.parse_args()

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    emails_df, urls_df = build_lab_dataset()

    if args.iscx_csv and args.iscx_csv.exists():
        ext_df = pd.read_csv(args.iscx_csv)
        if {"url", "label"}.issubset(ext_df.columns):
            ext_df["group"] = ext_df["url"].astype(str).str.slice(0, 30)
            urls_df = pd.concat([urls_df, ext_df[["url", "label", "group"]]], ignore_index=True)

    train_emails, test_emails = split_by_group(emails_df, test_size=0.30, seed=42)
    train_urls, test_urls = split_by_group(urls_df, test_size=0.30, seed=42)

    train_emails.to_csv(PROCESSED_DATA_DIR / "emails_train.csv", index=False)
    test_emails.to_csv(PROCESSED_DATA_DIR / "emails_test.csv", index=False)
    train_urls.to_csv(PROCESSED_DATA_DIR / "urls_train.csv", index=False)
    test_urls.to_csv(PROCESSED_DATA_DIR / "urls_test.csv", index=False)

    print(f"Emails train: {len(train_emails)} (phishing={int(train_emails['label'].sum())})")
    print(f"Emails test : {len(test_emails)} (phishing={int(test_emails['label'].sum())})")
    print(f"URLs train  : {len(train_urls)} (phishing={int(train_urls['label'].sum())})")
    print(f"URLs test   : {len(test_urls)} (phishing={int(test_urls['label'].sum())})")


if __name__ == "__main__":
    main()
