"""Recherche globale multi-entités, filtrée par les permissions du rôle."""
from __future__ import annotations

from core import auth, db

_ENTITIES = {
    "transactions": "transactions.read",
    "alerts": "alerts.manage",
    "investigations": "investigations.manage",
    "users": "users.manage",
    "models": "models.read",
    "incidents": "incidents.manage",
    "audit": "audit.read",
}


def allowed_entities(user: dict) -> list[str]:
    allowed = []
    for entity, perm in _ENTITIES.items():
        if entity == "alerts" and auth.can(user, "alerts"):
            allowed.append(entity)
        elif entity == "investigations" and auth.can(user, "investigations"):
            allowed.append(entity)
        elif entity == "incidents" and auth.can(user, "incidents"):
            allowed.append(entity)
        elif entity == "users" and auth.can(user, "users"):
            allowed.append(entity)
        elif entity == "audit" and auth.can(user, "audit"):
            allowed.append(entity)
        elif auth.has_perm(user, perm):
            allowed.append(entity)
    return allowed


def _like(term: str) -> str:
    return f"%{term.strip()}%"


def search_all(query: str, user: dict, limit: int = 5) -> dict[str, list[dict]]:
    query = (query or "").strip()
    if len(query) < 2:
        return {}
    term = _like(query)
    upper = f"%{query.strip().upper()}%"
    allowed = set(allowed_entities(user))
    results: dict[str, list[dict]] = {}

    if "transactions" in allowed:
        results["transactions"] = db.query_all(
            "SELECT id, external_id, channel, amount, score, risk_level, decision, occurred_at "
            "FROM transactions WHERE UPPER(external_id) LIKE ? OR UPPER(explanation_ref) LIKE ? "
            "ORDER BY occurred_at DESC LIMIT ?",
            (upper, upper, limit),
        )
    if "alerts" in allowed:
        results["alerts"] = db.query_all(
            """SELECT a.id, a.code, a.priority, a.status, a.title, t.external_id, t.channel
               FROM alerts a JOIN transactions t ON t.id = a.transaction_id
               WHERE UPPER(a.code) LIKE ? OR UPPER(t.external_id) LIKE ? OR UPPER(a.title) LIKE ?
               ORDER BY CASE a.priority WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1
                        WHEN 'MEDIUM' THEN 2 ELSE 3 END, a.created_at DESC LIMIT ?""",
            (upper, upper, upper, limit),
        )
    if "investigations" in allowed:
        results["investigations"] = db.query_all(
            """SELECT i.id, i.code, i.status, i.classification, t.external_id, t.channel
               FROM investigations i JOIN transactions t ON t.id = i.transaction_id
               WHERE UPPER(i.code) LIKE ? OR UPPER(t.external_id) LIKE ?
               ORDER BY i.updated_at DESC LIMIT ?""",
            (upper, upper, limit),
        )
    if "users" in allowed:
        results["users"] = db.query_all(
            "SELECT id, name, email, role, active FROM users "
            "WHERE UPPER(name) LIKE ? OR UPPER(email) LIKE ? ORDER BY name LIMIT ?",
            (upper, upper, limit),
        )
    if "models" in allowed:
        results["models"] = db.query_all(
            "SELECT id, channel, name, version, status, active, auc_pr FROM models "
            "WHERE UPPER(name) LIKE ? OR UPPER(channel) LIKE ? ORDER BY channel LIMIT ?",
            (upper, upper, limit),
        )
    if "incidents" in allowed:
        results["incidents"] = db.query_all(
            "SELECT id, code, title, severity, status, owner FROM incidents "
            "WHERE UPPER(code) LIKE ? OR UPPER(title) LIKE ? ORDER BY created_at DESC LIMIT ?",
            (upper, upper, limit),
        )
    if "audit" in allowed:
        results["audit"] = db.query_all(
            "SELECT id, ts, actor, action, target FROM audit_logs "
            "WHERE UPPER(actor) LIKE ? OR UPPER(action) LIKE ? OR UPPER(target) LIKE ? "
            "ORDER BY id DESC LIMIT ?",
            (upper, upper, upper, limit),
        )
    return {k: v for k, v in results.items() if v}
