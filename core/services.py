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
    """Enregistre les canaux manquants sans dupliquer ceux déjà présents."""
    existing = {
        row["channel"] for _, row in db.query_df("SELECT channel FROM models").iterrows()
    }
    for channel in ml.CHANNELS:
        if channel in existing:
            continue
        md = ml.model_metadata(channel)
        split = "groupé par client" if "client" in md["protocole"].lower() else "temporel"
        db.execute(
            "INSERT INTO models(id, channel, name, version, status, roc_auc, auc_pr, "
            "precision_score, recall_score, f1_score, threshold_f1, threshold_f2, trained_at, "
            "artifact_path, sha256, active, notes) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)",
            (db.new_id("MDL-"), channel, md["name"], "v1.0.0", "VALIDATED",
             round(md["roc_auc"], 4), round(md["auc_pr"], 4), round(md["precision"], 4),
             round(md["recall"], 4), round(md["f1"], 4), md["threshold_f1"], md["threshold_f2"],
             md["trained_at"], f"model/artifacts/{channel}.pkl", md["sha256"],
             f"Modèle de production — split {split}, seuils calibrés sur validation."),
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
                       explanation_ref: str | None = None, source_hash: str | None = None,
                       import_batch_id: str | None = None) -> str:
    tx_id = db.new_id("TX-")
    explanation_ref = explanation_ref or f"EXP-{tx_id[3:]}"
    db.execute(
        "INSERT INTO transactions(id, external_id, channel, amount, currency, score, probability, "
        "risk_level, decision, occurred_at, model_name, model_version, explanation_ref, "
        "features_json, preview_json, source_hash, import_batch_id, created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (tx_id, external_id, channel, float(amount), "USD", float(score), float(probability),
         risk_level, decision, occurred_at, model["name"], model["version"], explanation_ref,
         json.dumps(features, ensure_ascii=False), json.dumps(preview, ensure_ascii=False),
         source_hash, import_batch_id, db.now()),
    )
    return tx_id


_SORT_COLUMNS = {
    "transactions": {
        "occurred_at": "occurred_at", "amount": "amount", "score": "score",
        "external_id": "external_id", "channel": "channel", "risk_level": "risk_level",
        "decision": "decision",
    },
    "alerts": {
        "created_at": "a.created_at",
        "priority": ("CASE a.priority WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 "
                     "WHEN 'MEDIUM' THEN 2 ELSE 3 END"),
        "status": "a.status", "code": "a.code", "amount": "t.amount", "score": "t.score",
    },
    "investigations": {
        "updated_at": "i.updated_at", "status": "i.status", "classification": "i.classification",
        "code": "i.code", "amount": "t.amount", "score": "t.score",
    },
}


def _order_by(entity: str, sort: str | None, order: str | None, default: str) -> str:
    mapping = _SORT_COLUMNS[entity]
    column = mapping.get(str(sort or ""), mapping[default])
    direction = "ASC" if str(order or "").lower() == "asc" else "DESC"
    return f"ORDER BY {column} {direction}"


def _transaction_filters(period_days: int = 30, channel: str | None = None,
                         risk: list[str] | None = None, decision: list[str] | None = None,
                         search: str = "", min_amount: float | None = None,
                         max_amount: float | None = None,
                         date_from: str | None = None, date_to: str | None = None
                         ) -> tuple[list[str], list]:
    clauses = ["occurred_at >= datetime('now', ?)"]
    params: list = [f"-{int(period_days)} days"]
    if date_from:
        clauses.append("occurred_at >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("occurred_at <= ?")
        params.append(date_to)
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
        term = f"%{search.strip().upper()}%"
        clauses.append("(UPPER(external_id) LIKE ? OR UPPER(explanation_ref) LIKE ?)")
        params.extend([term, term])
    if min_amount is not None:
        clauses.append("amount >= ?")
        params.append(float(min_amount))
    if max_amount is not None:
        clauses.append("amount <= ?")
        params.append(float(max_amount))
    return clauses, params


def transactions_df(period_days: int = 30, channel: str | None = None,
                    risk: list[str] | None = None, decision: list[str] | None = None,
                    search: str = "", min_amount: float | None = None,
                    max_amount: float | None = None, date_from: str | None = None,
                    date_to: str | None = None, limit: int | None = None,
                    offset: int = 0, sort: str | None = None,
                    order: str | None = None) -> pd.DataFrame:
    clauses, params = _transaction_filters(
        period_days, channel, risk, decision, search, min_amount, max_amount,
        date_from, date_to,
    )
    sql = (
        f"SELECT * FROM transactions WHERE {' AND '.join(clauses)} "
        f"{_order_by('transactions', sort, order, 'occurred_at')}, id DESC"
    )
    if limit is not None:
        sql += f" LIMIT {int(limit)} OFFSET {max(int(offset), 0)}"
    return db.query_df(sql, tuple(params))


def transactions_count(period_days: int = 30, channel: str | None = None,
                       risk: list[str] | None = None, decision: list[str] | None = None,
                       search: str = "", min_amount: float | None = None,
                       max_amount: float | None = None, date_from: str | None = None,
                       date_to: str | None = None) -> int:
    clauses, params = _transaction_filters(
        period_days, channel, risk, decision, search, min_amount, max_amount,
        date_from, date_to,
    )
    return int(db.scalar(
        f"SELECT COUNT(*) FROM transactions WHERE {' AND '.join(clauses)}", tuple(params)
    ))


def transactions_page(period_days: int = 30, channel: str | None = None,
                      risk: list[str] | None = None, decision: list[str] | None = None,
                      search: str = "", min_amount: float | None = None,
                      max_amount: float | None = None, date_from: str | None = None,
                      date_to: str | None = None, page: int = 1,
                      page_size: int = 50, sort: str | None = None,
                      order: str | None = None) -> tuple[pd.DataFrame, int]:
    """Pagination serveur réelle : COUNT + LIMIT/OFFSET, sans plafond arbitraire."""
    page = max(int(page), 1)
    page_size = min(max(int(page_size), 1), 500)
    total = transactions_count(period_days, channel, risk, decision, search,
                               min_amount, max_amount, date_from, date_to)
    df = transactions_df(
        period_days, channel, risk, decision, search, min_amount, max_amount,
        date_from, date_to, limit=page_size, offset=(page - 1) * page_size,
        sort=sort, order=order,
    )
    return df, total


def transactions_summary(period_days: int = 30, channel: str | None = None,
                         risk: list[str] | None = None, decision: list[str] | None = None,
                         search: str = "", min_amount: float | None = None,
                         max_amount: float | None = None, date_from: str | None = None,
                         date_to: str | None = None) -> dict:
    """Agrégats globaux sur l'ensemble des lignes filtrées (pas seulement la page)."""
    clauses, params = _transaction_filters(
        period_days, channel, risk, decision, search, min_amount, max_amount,
        date_from, date_to,
    )
    row = db.query_one(
        "SELECT COUNT(*) AS n, AVG(score) AS avg_score, COALESCE(SUM(amount), 0) AS volume, "
        "COALESCE(SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END), 0) AS blocks, "
        "COALESCE(SUM(CASE WHEN decision = 'REVIEW' THEN 1 ELSE 0 END), 0) AS reviews "
        f"FROM transactions WHERE {' AND '.join(clauses)}",
        tuple(params),
    ) or {}
    return {
        "count": int(row.get("n") or 0),
        "avg_score": float(row.get("avg_score") or 0.0),
        "volume": float(row.get("volume") or 0.0),
        "blocks": int(row.get("blocks") or 0),
        "reviews": int(row.get("reviews") or 0),
    }


def transactions_export_df(period_days: int = 30, channel: str | None = None,
                           risk: list[str] | None = None, decision: list[str] | None = None,
                           search: str = "", min_amount: float | None = None,
                           max_amount: float | None = None, date_from: str | None = None,
                           date_to: str | None = None, sort: str | None = None,
                           order: str | None = None) -> pd.DataFrame:
    """Toutes les lignes filtrées, sans pagination (export)."""
    return transactions_df(
        period_days, channel, risk, decision, search, min_amount, max_amount,
        date_from, date_to, limit=None, sort=sort, order=order,
    )


def count_transactions(period_days: int = 30, decision: str | None = None) -> int:
    clauses = ["occurred_at >= datetime('now', ?)"]
    params: list = [f"-{int(period_days)} days"]
    if decision:
        clauses.append("decision = ?")
        params.append(decision)
    return int(db.scalar(
        f"SELECT COUNT(*) FROM transactions WHERE {' AND '.join(clauses)}", tuple(params)
    ))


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
        from core import auth
        for admin in auth.users_by_role("admin"):
            db.notify(admin["email"], "Nouvelle alerte", f"{code} — {title}", "warning")
    return alert_id


def add_alert_event(alert_id: str, actor: str, action: str, note: str = "") -> None:
    db.execute(
        "INSERT INTO alert_events(id, alert_id, actor, action, note, created_at) VALUES(?,?,?,?,?,?)",
        (db.new_id("EVT-"), alert_id, actor, action, note, db.now()),
    )


def _alert_filters(status: list[str] | None = None, priority: list[str] | None = None,
                   channel: str | None = None, period_days: int = 365,
                   search: str = "") -> tuple[list[str], list]:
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
        term = f"%{search.strip().upper()}%"
        clauses.append("(UPPER(a.code) LIKE ? OR UPPER(t.external_id) LIKE ? OR UPPER(a.title) LIKE ?)")
        params.extend([term, term, term])
    return clauses, params


def alerts_df(status: list[str] | None = None, priority: list[str] | None = None,
              channel: str | None = None, period_days: int = 365,
              search: str = "", limit: int | None = None, offset: int = 0,
              sort: str | None = None, order: str | None = None) -> pd.DataFrame:
    clauses, params = _alert_filters(status, priority, channel, period_days, search)
    sql = (
        f"""SELECT a.*, t.external_id, t.channel, t.amount, t.score, t.decision,
                   t.occurred_at, t.risk_level
            FROM alerts a JOIN transactions t ON t.id = a.transaction_id
            WHERE {' AND '.join(clauses)}
            {_order_by('alerts', sort, order, 'created_at')}, a.created_at DESC"""
    )
    if limit is not None:
        sql += f" LIMIT {int(limit)} OFFSET {max(int(offset), 0)}"
    return db.query_df(sql, tuple(params))


def alerts_count(status: list[str] | None = None, priority: list[str] | None = None,
                 channel: str | None = None, period_days: int = 365,
                 search: str = "") -> int:
    clauses, params = _alert_filters(status, priority, channel, period_days, search)
    return int(db.scalar(
        "SELECT COUNT(*) FROM alerts a JOIN transactions t ON t.id = a.transaction_id "
        f"WHERE {' AND '.join(clauses)}", tuple(params)
    ))


def alerts_page(status: list[str] | None = None, priority: list[str] | None = None,
                channel: str | None = None, period_days: int = 365, search: str = "",
                page: int = 1, page_size: int = 25, sort: str | None = None,
                order: str | None = None) -> tuple[pd.DataFrame, int]:
    page = max(int(page), 1)
    page_size = min(max(int(page_size), 1), 500)
    total = alerts_count(status, priority, channel, period_days, search)
    df = alerts_df(status, priority, channel, period_days, search,
                   limit=page_size, offset=(page - 1) * page_size,
                   sort=sort, order=order)
    return df, total


def alerts_summary(status: list[str] | None = None, priority: list[str] | None = None,
                   channel: str | None = None, period_days: int = 365,
                   search: str = "") -> dict:
    clauses, params = _alert_filters(status, priority, channel, period_days, search)
    row = db.query_one(
        "SELECT COUNT(*) AS n, "
        "COALESCE(SUM(CASE WHEN a.status = 'CLOSED' THEN 1 ELSE 0 END), 0) AS closed, "
        "COALESCE(SUM(CASE WHEN a.status = 'INVESTIGATING' THEN 1 ELSE 0 END), 0) AS investigating, "
        "COALESCE(SUM(CASE WHEN a.priority = 'CRITICAL' THEN 1 ELSE 0 END), 0) AS critical, "
        "COALESCE(SUM(CASE WHEN a.priority = 'HIGH' THEN 1 ELSE 0 END), 0) AS high "
        "FROM alerts a JOIN transactions t ON t.id = a.transaction_id "
        f"WHERE {' AND '.join(clauses)}",
        tuple(params),
    ) or {}
    return {
        "count": int(row.get("n") or 0),
        "closed": int(row.get("closed") or 0),
        "investigating": int(row.get("investigating") or 0),
        "critical": int(row.get("critical") or 0),
        "high": int(row.get("high") or 0),
    }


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


def _investigation_filters(status: list[str] | None = None,
                           classification: list[str] | None = None,
                           assigned_to: str | None = None,
                           search: str = "") -> tuple[list[str], list]:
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
        term = f"%{search.strip().upper()}%"
        clauses.append("(UPPER(i.code) LIKE ? OR UPPER(t.external_id) LIKE ?)")
        params.extend([term, term])
    return clauses, params


def investigations_df(status: list[str] | None = None, classification: list[str] | None = None,
                      assigned_to: str | None = None, search: str = "",
                      limit: int | None = None, offset: int = 0,
                      sort: str | None = None, order: str | None = None) -> pd.DataFrame:
    clauses, params = _investigation_filters(status, classification, assigned_to, search)
    sql = (
        f"""SELECT i.*, t.external_id, t.channel, t.amount, t.score, t.risk_level,
                   t.decision, t.occurred_at
            FROM investigations i JOIN transactions t ON t.id = i.transaction_id
            WHERE {' AND '.join(clauses)}
            {_order_by('investigations', sort, order, 'updated_at')}, i.id DESC"""
    )
    if limit is not None:
        sql += f" LIMIT {int(limit)} OFFSET {max(int(offset), 0)}"
    return db.query_df(sql, tuple(params))


def investigations_count(status: list[str] | None = None,
                         classification: list[str] | None = None,
                         assigned_to: str | None = None, search: str = "") -> int:
    clauses, params = _investigation_filters(status, classification, assigned_to, search)
    return int(db.scalar(
        "SELECT COUNT(*) FROM investigations i JOIN transactions t ON t.id = i.transaction_id "
        f"WHERE {' AND '.join(clauses)}", tuple(params)
    ))


def investigations_page(status: list[str] | None = None,
                        classification: list[str] | None = None,
                        assigned_to: str | None = None, search: str = "",
                        page: int = 1, page_size: int = 25,
                        sort: str | None = None,
                        order: str | None = None) -> tuple[pd.DataFrame, int]:
    page = max(int(page), 1)
    page_size = min(max(int(page_size), 1), 500)
    total = investigations_count(status, classification, assigned_to, search)
    df = investigations_df(status, classification, assigned_to, search,
                           limit=page_size, offset=(page - 1) * page_size,
                           sort=sort, order=order)
    return df, total


def investigations_export_df(status: list[str] | None = None,
                             classification: list[str] | None = None,
                             assigned_to: str | None = None, search: str = "",
                             sort: str | None = None,
                             order: str | None = None) -> pd.DataFrame:
    """Toutes les investigations filtrées, sans pagination (export)."""
    return investigations_df(status, classification, assigned_to, search,
                             limit=None, sort=sort, order=order)


def alerts_export_df(status: list[str] | None = None, priority: list[str] | None = None,
                     channel: str | None = None, period_days: int = 365,
                     search: str = "", sort: str | None = None,
                     order: str | None = None) -> pd.DataFrame:
    """Toutes les alertes filtrées, sans pagination (export)."""
    return alerts_df(status, priority, channel, period_days, search,
                     limit=None, sort=sort, order=order)


def investigations_summary(status: list[str] | None = None,
                           classification: list[str] | None = None,
                           assigned_to: str | None = None, search: str = "") -> dict:
    clauses, params = _investigation_filters(status, classification, assigned_to, search)
    row = db.query_one(
        "SELECT COUNT(*) AS n, "
        "COALESCE(SUM(CASE WHEN i.status != 'CLOSED' THEN 1 ELSE 0 END), 0) AS open, "
        "COALESCE(SUM(CASE WHEN i.classification = 'CONFIRMED_FRAUD' THEN 1 ELSE 0 END), 0) AS confirmed, "
        "COALESCE(SUM(CASE WHEN i.classification = 'PENDING' THEN 1 ELSE 0 END), 0) AS pending, "
        "COALESCE(SUM(CASE WHEN i.status = 'CLOSED' THEN 1 ELSE 0 END), 0) AS closed "
        "FROM investigations i JOIN transactions t ON t.id = i.transaction_id "
        f"WHERE {' AND '.join(clauses)}",
        tuple(params),
    ) or {}
    return {key: int(row.get(key) or 0) for key in ("n", "open", "confirmed", "pending", "closed")}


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
# Vues sauvegardées
# ---------------------------------------------------------------------------
def save_view(owner_email: str, name: str, page: str, filters: dict,
              is_shared: bool, actor: str, role: str,
              role_scope: str | None = None) -> str:
    name = (name or "").strip()
    if not name:
        raise ValueError("Le nom de la vue est obligatoire.")
    if len(name) > 80:
        raise ValueError("Le nom de la vue est trop long (80 caractères maximum).")
    role_scope = (role_scope or "").strip() or None
    view_id = db.new_id("VIEW-")
    db.execute(
        "INSERT INTO saved_views(id, owner_email, name, page, filters_json, is_shared, "
        "role_scope, created_at) VALUES(?,?,?,?,?,?,?,?)",
        (view_id, owner_email, name, page, json.dumps(filters, ensure_ascii=False, sort_keys=True),
         int(bool(is_shared)), role_scope, db.now()),
    )
    db.record_audit(actor, role, "SAVED_VIEW_CREATED", name,
                    {"page": page, "shared": bool(is_shared), "role_scope": role_scope})
    return view_id


def list_saved_views(owner_email: str, page: str, role: str | None = None) -> list[dict]:
    rows = db.query_all(
        "SELECT * FROM saved_views WHERE page = ? AND (owner_email = ? "
        "OR (role_scope IS NOT NULL AND role_scope = ?) OR is_shared = 1) "
        "ORDER BY (owner_email = ?) DESC, name",
        (page, owner_email, role or "", owner_email),
    )
    for row in rows:
        try:
            row["filters"] = json.loads(row["filters_json"])
        except Exception:
            row["filters"] = {}
    return rows


def delete_saved_view(view_id: str, owner_email: str, is_admin: bool,
                      actor: str, role: str) -> None:
    row = db.query_one("SELECT * FROM saved_views WHERE id = ?", (view_id,))
    if not row:
        return
    if row["owner_email"] != owner_email and not is_admin:
        raise ValueError("Vous ne pouvez supprimer que vos propres vues.")
    db.execute("DELETE FROM saved_views WHERE id = ?", (view_id,))
    db.record_audit(actor, role, "SAVED_VIEW_DELETED", row["name"], {"page": row["page"]})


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
