"""Services métier : transactions, alertes, investigations, modèles, incidents."""
from __future__ import annotations

import json
import os

import pandas as pd

from core import db, ml

PRIORITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
ALERT_STATUSES = ["OPEN", "ACKNOWLEDGED", "INVESTIGATING", "CLOSED"]
INVESTIGATION_STATUSES = ["OPEN", "IN_PROGRESS", "CLOSED"]
CLASSIFICATIONS = ["PENDING", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "INCONCLUSIVE"]
INCIDENT_STATUSES = ["OPEN", "INVESTIGATING", "MITIGATED", "CLOSED"]


# ---------------------------------------------------------------------------
# Modèles
# ---------------------------------------------------------------------------
def seed_models() -> None:
    if db.scalar("SELECT COUNT(*) FROM models") > 0:
        return
    for channel in ml.CHANNELS:
        md = ml.model_metadata(channel)
        db.execute(
            "INSERT INTO models(id, channel, name, version, status, roc_auc, auc_pr, "
            "precision_score, recall_score, f1_score, threshold_f1, threshold_f2, trained_at, "
            "artifact_path, sha256, active, notes) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)",
            (db.new_id("MDL-"), channel, md["name"], "v1.0.0", "VALIDATED",
             round(md["roc_auc"], 4), round(md["auc_pr"], 4), round(md["precision"], 4),
             round(md["recall"], 4), round(md["f1"], 4), md["threshold_f1"], md["threshold_f2"],
             md["trained_at"], f"model/artifacts/{channel}.pkl", md["sha256"],
             "Modèle de production — split temporel, seuils calibrés sur validation."),
        )


def list_models() -> pd.DataFrame:
    return db.query_df("SELECT * FROM models ORDER BY channel, status")


def get_model(model_id: str):
    return db.query_one("SELECT * FROM models WHERE id = ?", (model_id,))


def get_active_model(channel: str):
    return db.query_one("SELECT * FROM models WHERE channel = ? AND active = 1", (channel,))


def verify_model_integrity(model: dict) -> tuple[bool, str]:
    path = os.path.join(db.BASE_DIR, model["artifact_path"])
    if not os.path.exists(path):
        return False, "Artefact introuvable sur le disque."
    import hashlib
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    if digest != model["sha256"]:
        return False, "Empreinte SHA-256 différente : artefact modifié ou corrompu."
    return True, "Empreinte SHA-256 conforme."


def activate_model(model_id: str, actor: str, role: str) -> None:
    model = get_model(model_id)
    if not model:
        raise ValueError("Modèle inconnu.")
    if model["status"] != "VALIDATED":
        raise ValueError("Seuls les modèles VALIDATED peuvent être activés.")
    ok, message = verify_model_integrity(model)
    if not ok:
        raise ValueError(message)
    with db.connect() as conn:
        conn.execute("UPDATE models SET active = 0 WHERE channel = ?", (model["channel"],))
        conn.execute("UPDATE models SET active = 1 WHERE id = ?", (model_id,))
        conn.commit()
    db.record_audit(actor, role, "MODEL_ACTIVATED", model["name"],
                    {"channel": model["channel"], "version": model["version"]})
    db.notify(actor, "Modèle activé", f"{model['name']} {model['version']} est désormais actif.", "success")


def register_failed_check(model_id: str, actor: str, role: str, message: str) -> None:
    db.record_audit(actor, role, "MODEL_INTEGRITY_CHECK_FAILED", model_id, {"message": message}, )
    db.notify(actor, "Intégrité modèle compromise", message, "critical")


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------
def insert_transaction(*, external_id: str, channel: str, amount: float, score: float,
                       probability: float, risk_level: str, decision: str,
                       occurred_at: str, model: dict, features: dict, preview: dict,
                       explanation_ref: str | None = None) -> str:
    tx_id = db.new_id("TX-")
    explanation_ref = explanation_ref or f"EXP-{tx_id[3:]}"
    db.execute(
        "INSERT INTO transactions(id, external_id, channel, amount, currency, score, probability, "
        "risk_level, decision, occurred_at, model_name, model_version, explanation_ref, "
        "features_json, preview_json, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (tx_id, external_id, channel, float(amount), "USD", float(score), float(probability),
         risk_level, decision, occurred_at, model["name"], model["version"], explanation_ref,
         json.dumps(features, ensure_ascii=False), json.dumps(preview, ensure_ascii=False), db.now()),
    )
    return tx_id


def transactions_df(period_days: int = 30, channel: str | None = None,
                    risk: list[str] | None = None, decision: list[str] | None = None,
                    search: str = "", min_amount: float | None = None,
                    max_amount: float | None = None) -> pd.DataFrame:
    clauses = ["occurred_at >= datetime('now', ?)"]
    params: list = [f"-{int(period_days)} days"]
    if channel and channel != "Tous":
        clauses.append("channel = ?")
        params.append(channel)
    if risk:
        clauses.append(f"risk_level IN ({','.join('?' * len(risk))})")
        params.extend(risk)
    if decision:
        clauses.append(f"decision IN ({','.join('?' * len(decision))})")
        params.extend(decision)
    if search:
        clauses.append("(external_id LIKE ? OR explanation_ref LIKE ?)")
        params.extend([f"%{search.upper()}%", f"%{search.upper()}%"])
    if min_amount is not None:
        clauses.append("amount >= ?")
        params.append(float(min_amount))
    if max_amount is not None:
        clauses.append("amount <= ?")
        params.append(float(max_amount))
    return db.query_df(
        f"SELECT * FROM transactions WHERE {' AND '.join(clauses)} "
        "ORDER BY occurred_at DESC LIMIT 2000", tuple(params)
    )


def get_transaction(tx_id: str):
    return db.query_one("SELECT * FROM transactions WHERE id = ?", (tx_id,))


def get_transaction_by_external(external_id: str):
    return db.query_one("SELECT * FROM transactions WHERE external_id = ?", (external_id,))


def transaction_history(channel: str, limit: int = 8) -> pd.DataFrame:
    return db.query_df(
        "SELECT external_id, amount, score, risk_level, decision, occurred_at "
        "FROM transactions WHERE channel = ? ORDER BY occurred_at DESC LIMIT ?",
        (channel, limit),
    )


# ---------------------------------------------------------------------------
# Alertes
# ---------------------------------------------------------------------------
def create_alert(tx: dict, actor: str = "system", role: str = "system", notify: bool = True) -> str | None:
    existing = db.query_one("SELECT id FROM alerts WHERE transaction_id = ?", (tx["id"],))
    if existing:
        return existing["id"]
    alert_id = db.new_id("ALR-")
    code = "ALR-" + alert_id[4:9]
    title = f"Score {tx['score']:.0f}/100 — {ml.CHANNELS[tx['channel']]['label']}"
    description = (
        f"Transaction {tx['external_id']} classée {tx['risk_level']} "
        f"avec une recommandation {tx['decision']}."
    )
    db.execute(
        "INSERT INTO alerts(id, code, transaction_id, priority, status, assigned_to, title, "
        "description, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (alert_id, code, tx["id"], tx["risk_level"], "OPEN", None, title, description,
         db.now(), db.now()),
    )
    add_alert_event(alert_id, actor, "CREATED", "Alerte générée automatiquement par le moteur ML.")
    if notify:
        db.notify("admin@fraudguard.ai", "Nouvelle alerte", f"{code} — {title}", "warning")
    return alert_id


def add_alert_event(alert_id: str, actor: str, action: str, note: str = "") -> None:
    db.execute(
        "INSERT INTO alert_events(id, alert_id, actor, action, note, created_at) VALUES(?,?,?,?,?,?)",
        (db.new_id("EVT-"), alert_id, actor, action, note, db.now()),
    )


def alerts_df(status: list[str] | None = None, priority: list[str] | None = None,
              channel: str | None = None, period_days: int = 365,
              search: str = "") -> pd.DataFrame:
    clauses = ["a.created_at >= datetime('now', ?)"]
    params: list = [f"-{int(period_days)} days"]
    if status:
        clauses.append(f"a.status IN ({','.join('?' * len(status))})")
        params.extend(status)
    if priority:
        clauses.append(f"a.priority IN ({','.join('?' * len(priority))})")
        params.extend(priority)
    if channel and channel != "Tous":
        clauses.append("t.channel = ?")
        params.append(channel)
    if search:
        clauses.append("(a.code LIKE ? OR t.external_id LIKE ?)")
        params.extend([f"%{search.upper()}%", f"%{search.upper()}%"])
    return db.query_df(
        f"""SELECT a.*, t.external_id, t.channel, t.amount, t.score, t.decision,
                   t.occurred_at, t.risk_level
            FROM alerts a JOIN transactions t ON t.id = a.transaction_id
            WHERE {' AND '.join(clauses)}
            ORDER BY CASE a.priority WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1
                     WHEN 'MEDIUM' THEN 2 ELSE 3 END, a.created_at DESC""",
        tuple(params),
    )


def get_alert(alert_id: str):
    return db.query_one(
        """SELECT a.*, t.external_id, t.channel, t.amount, t.score, t.decision,
                  t.occurred_at, t.risk_level, t.explanation_ref
           FROM alerts a JOIN transactions t ON t.id = a.transaction_id WHERE a.id = ?""",
        (alert_id,),
    )


def update_alert(alert_id: str, actor: str, role: str, status: str | None = None,
                 assigned_to: str | None = None, note: str = "") -> None:
    alert = get_alert(alert_id)
    if not alert:
        raise ValueError("Alerte inconnue.")
    fields, params = [], []
    if status and status != alert["status"]:
        if status not in ALERT_STATUSES:
            raise ValueError("Statut d'alerte invalide.")
        fields.append("status = ?")
        params.append(status)
    if assigned_to is not None and assigned_to != alert["assigned_to"]:
        fields.append("assigned_to = ?")
        params.append(assigned_to)
    if not fields:
        return
    fields.append("updated_at = ?")
    params.append(db.now())
    db.execute(f"UPDATE alerts SET {', '.join(fields)} WHERE id = ?", (*params, alert_id))
    action = "ASSIGNED" if assigned_to is not None else "STATUS_CHANGED"
    add_alert_event(alert_id, actor, action, note or f"Nouveau statut : {status or alert['status']}")
    db.record_audit(actor, role, "ALERT_UPDATED", alert["code"],
                    {"status": status, "assigned_to": assigned_to})


def alert_events(alert_id: str) -> pd.DataFrame:
    return db.query_df(
        "SELECT actor, action, note, created_at FROM alert_events WHERE alert_id = ? ORDER BY created_at",
        (alert_id,),
    )


# ---------------------------------------------------------------------------
# Investigations
# ---------------------------------------------------------------------------
def create_investigation(alert_id: str, actor: str, role: str) -> str:
    alert = get_alert(alert_id)
    if not alert:
        raise ValueError("Alerte inconnue.")
    existing = db.query_one("SELECT id FROM investigations WHERE alert_id = ?", (alert_id,))
    if existing:
        return existing["id"]
    inv_id = db.new_id("INV-")
    code = "INV-" + inv_id[4:9]
    db.execute(
        "INSERT INTO investigations(id, code, alert_id, transaction_id, status, classification, "
        "assigned_to, conclusion, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (inv_id, code, alert_id, alert["transaction_id"], "OPEN", "PENDING",
         alert["assigned_to"] or actor, "", db.now(), db.now()),
    )
    add_alert_event(alert_id, actor, "INVESTIGATION_OPENED", f"Dossier {code} créé.")
    db.execute("UPDATE alerts SET status = 'INVESTIGATING', updated_at = ? WHERE id = ?",
               (db.now(), alert_id))
    db.record_audit(actor, role, "INVESTIGATION_CREATED", code, {"alert": alert["code"]})
    return inv_id


def investigations_df(status: list[str] | None = None, classification: list[str] | None = None,
                      assigned_to: str | None = None, search: str = "") -> pd.DataFrame:
    clauses, params = ["1=1"], []
    if status:
        clauses.append(f"i.status IN ({','.join('?' * len(status))})")
        params.extend(status)
    if classification:
        clauses.append(f"i.classification IN ({','.join('?' * len(classification))})")
        params.extend(classification)
    if assigned_to:
        clauses.append("i.assigned_to = ?")
        params.append(assigned_to)
    if search:
        clauses.append("(i.code LIKE ? OR t.external_id LIKE ?)")
        params.extend([f"%{search.upper()}%", f"%{search.upper()}%"])
    return db.query_df(
        f"""SELECT i.*, t.external_id, t.channel, t.amount, t.score, t.risk_level,
                   t.decision, t.occurred_at
            FROM investigations i JOIN transactions t ON t.id = i.transaction_id
            WHERE {' AND '.join(clauses)} ORDER BY i.updated_at DESC""", tuple(params)
    )


def get_investigation(inv_id: str):
    return db.query_one(
        """SELECT i.*, t.external_id, t.channel, t.amount, t.score, t.risk_level,
                  t.decision, t.explanation_ref, a.code AS alert_code
           FROM investigations i JOIN transactions t ON t.id = i.transaction_id
           LEFT JOIN alerts a ON a.id = i.alert_id WHERE i.id = ?""", (inv_id,)
    )


def add_investigation_note(inv_id: str, actor: str, note: str) -> None:
    if not note.strip():
        raise ValueError("La note ne peut pas être vide.")
    db.execute(
        "INSERT INTO investigation_notes(id, investigation_id, actor, note, created_at) "
        "VALUES(?,?,?,?,?)", (db.new_id("NTE-"), inv_id, actor, note.strip(), db.now())
    )
    db.execute("UPDATE investigations SET updated_at = ? WHERE id = ?", (db.now(), inv_id))


def investigation_notes(inv_id: str) -> pd.DataFrame:
    return db.query_df(
        "SELECT actor, note, created_at FROM investigation_notes WHERE investigation_id = ? "
        "ORDER BY created_at", (inv_id,)
    )


def update_investigation(inv_id: str, actor: str, role: str, *, assigned_to: str | None = None,
                         status: str | None = None, classification: str | None = None,
                         conclusion: str | None = None) -> None:
    inv = get_investigation(inv_id)
    if not inv:
        raise ValueError("Investigation inconnue.")
    if classification and classification not in CLASSIFICATIONS:
        raise ValueError("Classification invalide.")
    if status and status not in INVESTIGATION_STATUSES:
        raise ValueError("Statut invalide.")
    if classification and classification != "PENDING" and status is None:
        status = "CLOSED"
    fields, params = [], []
    for key, value in (("assigned_to", assigned_to), ("status", status),
                       ("classification", classification), ("conclusion", conclusion)):
        if value is not None and value != inv[key]:
            fields.append(f"{key} = ?")
            params.append(value)
    if not fields:
        return
    fields.append("updated_at = ?")
    params.append(db.now())
    db.execute(f"UPDATE investigations SET {', '.join(fields)} WHERE id = ?", (*params, inv_id))
    db.record_audit(actor, role, "INVESTIGATION_UPDATED", inv["code"],
                    {"status": status, "classification": classification})
    if classification and classification != "PENDING":
        db.notify(actor, "Investigation clôturée",
                  f"{inv['code']} — {classification}", "success")


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------
def incidents_df() -> pd.DataFrame:
    return db.query_df("SELECT * FROM incidents ORDER BY created_at DESC")


def create_incident(title: str, severity: str, description: str, owner: str,
                    actor: str, role: str) -> str:
    if severity not in ml.RISK_ORDER:
        raise ValueError("Sévérité invalide.")
    incident_id = db.new_id("INC-")
    code = "INC-" + incident_id[4:9]
    db.execute(
        "INSERT INTO incidents(id, code, title, severity, status, owner, description, "
        "created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
        (incident_id, code, title, severity, "OPEN", owner, description, db.now(), db.now()),
    )
    db.record_audit(actor, role, "INCIDENT_CREATED", code, {"severity": severity})
    db.notify(owner, "Nouvel incident", f"{code} — {title}", "critical")
    return incident_id


def update_incident(incident_id: str, status: str, actor: str, role: str,
                    note: str = "") -> None:
    if status not in INCIDENT_STATUSES:
        raise ValueError("Statut d'incident invalide.")
    resolved = db.now() if status == "CLOSED" else None
    db.execute(
        "UPDATE incidents SET status = ?, updated_at = ?, resolved_at = ? WHERE id = ?",
        (status, db.now(), resolved, incident_id),
    )
    db.record_audit(actor, role, "INCIDENT_UPDATED", incident_id, {"status": status, "note": note})


def get_incident(incident_id: str):
    return db.query_one("SELECT * FROM incidents WHERE id = ?", (incident_id,))
