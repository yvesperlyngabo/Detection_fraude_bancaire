"""Jeu de démonstration FraudGuard AI, construit à partir des artefacts entraînés.

Aucun fichier brut n'est requis au runtime : l'échantillon d'aperçu contenu dans
chaque artefact suffit à générer des transactions scorées par le vrai modèle.
Les données personnelles présentes dans certains jeux ne sont jamais persistées :
seules les features numériques et un aperçu strictement non sensible le sont.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core import auth, db, ml, services
from model import sources

rng = np.random.default_rng(42)
random.seed(42)

PREVIEW_KEYS = {
    "card_banking": ["Time", "Amount"],
    "mobile_money": ["step", "type", "amount"],
    "ecommerce": ["trans_date_trans_time", "category", "merchant", "amt", "city_pop"],
    "bank_transaction": ["Type de transaction", "Montant", "Localisation"],
}
TARGET_COLUMNS = {
    "card_banking": "Class", "mobile_money": "isFraud",
    "ecommerce": "is_fraud", "bank_transaction": "Target",
}


def _candidate_rows(channel: str, n: int) -> pd.DataFrame:
    """Échantillonne et perturbe l'aperçu de l'artefact pour couvrir tous les risques."""
    art = ml.load_artifact(channel)
    raw = art["echantillon_brut"].drop(
        columns=[c for c in TARGET_COLUMNS.values() if c in art["echantillon_brut"].columns],
        errors="ignore",
    )
    rows = raw.sample(n=n, replace=True, random_state=42).reset_index(drop=True)
    for col in rows.columns:
        if not pd.api.types.is_numeric_dtype(rows[col]):
            continue
        values = rows[col].astype(float)
        if col in ("Time", "unix_time"):
            rows[col] = values + rng.normal(0, 86_400 * 2.5, len(rows))
        elif col in ("Amount", "amt", "amount", "Montant"):
            base = np.maximum(values.to_numpy(float), 1.0)
            rows[col] = np.exp(rng.normal(np.log(base), 1.15))
        elif col == "step":
            rows[col] = np.clip(values + rng.integers(-200, 200, len(rows)), 1, 743)
        elif col == "city_pop":
            rows[col] = np.maximum(values * rng.uniform(0.2, 3.0, len(rows)), 100)
        elif col.startswith("V") and col[1:].isdigit():
            rows[col] = values * rng.uniform(0.4, 3.2, len(rows))
    return rows


def _preview(channel: str, raw: pd.DataFrame, i: int) -> dict:
    row = raw.iloc[i]
    data = {}
    for key in PREVIEW_KEYS[channel]:
        value = row.get(key)
        if isinstance(value, (np.floating, np.integer)):
            value = float(value)
        data[key] = None if pd.isna(value) else value
    return data


def _occurred_at(days_back: int = 60) -> str:
    seconds = int(rng.integers(0, days_back * 24 * 3600))
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S")


def seed_transactions(per_channel: int = 220) -> int:
    total = 0
    for channel in ml.CHANNELS:
        art = ml.load_artifact(channel)
        candidates = _candidate_rows(channel, max(per_channel * 6, 1500))
        features = sources.preparer_lignes(channel, candidates, art.get("etat"))
        scores = ml.score_prepared(channel, features)
        candidates = candidates.copy()
        candidates["_score"] = scores["score"].to_numpy()
        # Une partie des scores les plus élevés garantit des alertes crédibles ;
        # le reste conserve la distribution normale du canal.
        top = candidates.nlargest(min(12, len(candidates)), "_score")
        rest = candidates.drop(top.index).sample(
            n=min(per_channel - len(top), len(candidates) - len(top)), random_state=7
        )
        selected = pd.concat([top, rest]).sample(frac=1, random_state=11).reset_index(drop=True)

        # Les index ont été réinitialisés : on rescore le lot final pour garantir
        # l'alignement exact entre lignes brutes, features et résultats.
        selected = selected.drop(columns=["_score"]).reset_index(drop=True)
        final_features = sources.preparer_lignes(channel, selected, art.get("etat"))
        final_scores = ml.score_prepared(channel, final_features)
        model = services.get_active_model(channel)
        if model is None:
            services.seed_models()
            model = services.get_active_model(channel)
        if model is None:
            raise RuntimeError(f"Aucun modèle disponible pour {channel}.")

        amount_col = ml.CHANNELS[channel]["amount_col"]
        short = ml.CHANNELS[channel]["short"]
        for i in range(len(selected)):
            external_id = f"TX-{short}-{total + 1:06d}"
            tx_id = services.insert_transaction(
                external_id=external_id,
                channel=channel,
                amount=float(selected[amount_col].iloc[i]),
                score=float(final_scores["score"].iloc[i]),
                probability=float(final_scores["probability"].iloc[i]),
                risk_level=str(final_scores["risk_level"].iloc[i]),
                decision=str(final_scores["decision"].iloc[i]),
                occurred_at=_occurred_at(),
                model=model,
                features={k: float(v) for k, v in final_features.iloc[i].to_dict().items()},
                preview=_preview(channel, selected, i),
            )
            total += 1
            tx = services.get_transaction(tx_id)
            if tx["decision"] != "ACCEPT":
                services.create_alert(tx, notify=False)
    _ensure_alert_volume()
    return total


def _ensure_alert_volume(target: int = 36) -> None:
    """Complète la file avec des transactions réellement REVIEW/BLOCK."""
    missing = target - db.scalar("SELECT COUNT(*) FROM alerts")
    if missing <= 0:
        return
    rows = db.query_df(
        "SELECT * FROM transactions WHERE decision IN ('REVIEW','BLOCK') "
        "ORDER BY score DESC LIMIT ?", (missing,)
    )
    for _, tx in rows.iterrows():
        services.create_alert(tx.to_dict(), notify=False)


def seed_investigations() -> None:
    alerts = services.alerts_df().head(10)
    investigators = auth.users_by_role("analyst", "admin")
    if not investigators:
        return
    plan = [
        ("CONFIRMED_FRAUD", "CLOSED", "Montant inhabituel et vélocité anormale ; fraude confirmée par la banque."),
        ("CONFIRMED_FRAUD", "CLOSED", "Carte compromise utilisée sur un marchand à risque."),
        ("FALSE_POSITIVE", "CLOSED", "Client vérifié : déplacement professionnel documenté."),
        ("INCONCLUSIVE", "CLOSED", "Données insuffisantes pour trancher, dossier classé sans suite."),
        ("PENDING", "IN_PROGRESS", ""),
        ("PENDING", "OPEN", ""),
        ("PENDING", "OPEN", ""),
        ("FALSE_POSITIVE", "CLOSED", "Doublon de transaction, aucun impact financier."),
        ("CONFIRMED_FRAUD", "CLOSED", "Réseau de mules identifié sur le canal mobile money."),
        ("PENDING", "IN_PROGRESS", ""),
    ]
    for (classification, status, conclusion), (_, alert) in zip(plan, alerts.iterrows()):
        inv_id = services.create_investigation(alert["id"], "system", "system")
        owner = investigators[len(inv_id) % len(investigators)]
        services.update_investigation(
            inv_id, owner["email"], owner["role"],
            assigned_to=owner["email"], status=status,
            classification=classification, conclusion=conclusion or None,
        )
        services.add_investigation_note(
            inv_id, owner["email"],
            "Analyse initiale : vérification des signaux du moteur et de l'historique client.",
        )


def seed_incidents() -> None:
    if db.scalar("SELECT COUNT(*) FROM incidents") > 0:
        return
    plan = [
        ("Tentative d'accès massif à l'API de scoring", "HIGH", "INVESTIGATING",
         "yvesperlyngabo@fraudguard.local",
         "Volume anormal de requêtes provenant d'une plage IP inconnue ; rate limiting activé."),
        ("Artefact modèle modifié hors processus", "CRITICAL", "MITIGATED",
         "yvesperlyngabo@fraudguard.local",
         "Empreinte SHA-256 non conforme détectée sur un modèle expérimental ; artefact isolé."),
        ("Pic de faux positifs sur Mobile Money", "MEDIUM", "OPEN", "analyst@fraudguard.local",
         "Dérive de la distribution des montants après une campagne promotionnelle."),
        ("Échec de rotation des journaux d'audit", "LOW", "CLOSED",
         "yvesperlyngabo@fraudguard.local",
         "Job de rotation en échec pendant 2 h ; rattrapage effectué, aucune perte de logs."),
    ]
    for title, severity, status, owner, description in plan:
        incident_id = services.create_incident(
            title, severity, description, owner, "system", "system"
        )
        if status != "OPEN":
            services.update_incident(incident_id, status, "system", "system", "Traitement de démonstration.")


def seed_notifications() -> None:
    notes = [
        ("Bienvenue sur FraudGuard AI", "Le centre de supervision est opérationnel.", "success"),
        ("Alertes critiques à examiner", "Priorité maximale sur les canaux à fort volume.", "warning"),
        ("Modèle Mobile Money validé", "AUC-PR 0,343 — surveillance renforcée recommandée.", "info"),
        ("Rapport d'audit disponible", "La chaîne de hachage a été vérifiée avec succès.", "info"),
        ("Incident critique atténué", "L'artefact suspect a été isolé du registre.", "critical"),
    ]
    admins = auth.users_by_role("admin")
    for title, message, level in notes:
        if db.scalar("SELECT COUNT(*) FROM notifications WHERE title = ?", (title,)) == 0:
            for admin in admins:
                db.notify(admin["email"], title, message, level)


def seed_activity() -> None:
    if db.scalar("SELECT COUNT(*) FROM audit_logs") > 0:
        return
    db.record_audit("system", "system", "APPLICATION_STARTED", "FraudGuard AI",
                    {"version": "1.0.0", "environment": "demo"})
    db.record_audit("system", "system", "MODELS_LOADED", "model/artifacts",
                    {"channels": list(ml.CHANNELS), "auto_retrain": False})
    db.record_audit("yvesperlyngabo@fraudguard.local", "admin", "AUDIT_CHAIN_VERIFIED",
                    "audit_logs", {"result": "valid"})
    db.record_audit("analyst@fraudguard.local", "analyst", "ALERT_REVIEWED", "ALR-DEMO",
                    {"decision": "REVIEW"})


def ensure_base() -> None:
    """Prépare le strict nécessaire avant l'authentification (rapide)."""
    db.init_db()
    auth.seed_users()
    services.seed_models()


def ensure_seeded() -> None:
    """Charge le jeu de démonstration complet après connexion."""
    ensure_base()
    if db.scalar("SELECT COUNT(*) FROM transactions") == 0:
        seed_activity()
        seed_transactions()
        seed_investigations()
        seed_incidents()
        seed_notifications()
        db.set_setting("seeded_at", db.now())
