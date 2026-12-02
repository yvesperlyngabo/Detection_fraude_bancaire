"""Contrôle d'accès par rôle et gestion de l'équipe (application sans authentification).

L'accès est volontairement ouvert : le rôle courant est un sélecteur de démonstration
dans la barre latérale. Les permissions restent appliquées pour montrer la séparation
des responsabilités (analyste, investigateur, auditeur, administrateur, observateur).
"""
from __future__ import annotations

from core import db

ROLE_LABELS = {
    "admin": "Administrateur",
    "analyst": "Analyste fraude",
    "investigator": "Investigateur",
    "auditor": "Auditeur",
    "viewer": "Observateur",
}

PAGES = {
    "admin": ["dashboard", "transactions", "detection", "alerts", "investigations",
              "models", "monitoring", "users", "audit", "incidents", "settings"],
    "analyst": ["dashboard", "transactions", "detection", "alerts", "investigations",
                "models", "monitoring", "incidents", "settings"],
    "investigator": ["dashboard", "transactions", "alerts", "investigations",
                     "monitoring", "incidents", "settings"],
    "auditor": ["dashboard", "transactions", "models", "monitoring", "audit",
                "incidents", "settings"],
    "viewer": ["dashboard", "transactions", "models", "monitoring", "settings"],
}

ADMIN_ONLY = {"users"}

DEFAULT_USERS = [
    ("admin@fraudguard.ai", "Amina Diallo", "admin"),
    ("analyst@fraudguard.ai", "Moussa Traoré", "analyst"),
    ("investigator@fraudguard.ai", "Fatou Ndiaye", "investigator"),
    ("auditor@fraudguard.ai", "Jean Koffi", "auditor"),
    ("viewer@fraudguard.ai", "Awa Sow", "viewer"),
]


def seed_users() -> None:
    if db.scalar("SELECT COUNT(*) FROM users") > 0:
        return
    for email, name, role in DEFAULT_USERS:
        db.execute(
            "INSERT INTO users(id, email, name, role, active, created_at) "
            "VALUES(?,?,?,?,1,?)",
            (db.new_id("USR-"), email, name, role, db.now()),
        )


def list_users(active_only: bool = False) -> list[dict]:
    sql = "SELECT * FROM users"
    if active_only:
        sql += " WHERE active = 1"
    sql += " ORDER BY role, name"
    return [dict(r) for r in db.connect().execute(sql).fetchall()]


def get_user(user_id: str):
    return db.query_one("SELECT * FROM users WHERE id = ?", (user_id,))


def get_user_by_email(email: str):
    return db.query_one("SELECT * FROM users WHERE email = ?", (email.strip().lower(),))


def users_by_role(*roles: str) -> list[dict]:
    if not roles:
        return list_users(active_only=True)
    placeholders = ",".join("?" * len(roles))
    rows = db.connect().execute(
        f"SELECT * FROM users WHERE active = 1 AND role IN ({placeholders}) ORDER BY name", roles
    ).fetchall()
    return [dict(r) for r in rows]


def create_member(email: str, name: str, role: str, actor: str, actor_role: str) -> dict:
    email = email.strip().lower()
    name = name.strip()
    if "@" not in email:
        raise ValueError("Adresse e-mail invalide.")
    if not name:
        raise ValueError("Le nom est obligatoire.")
    if role not in ROLE_LABELS:
        raise ValueError("Rôle inconnu.")
    if get_user_by_email(email):
        raise ValueError("Cette adresse e-mail existe déjà.")
    user_id = db.new_id("USR-")
    db.execute(
        "INSERT INTO users(id, email, name, role, active, created_at) "
        "VALUES(?,?,?,?,1,?)",
        (user_id, email, name, role, db.now()),
    )
    db.record_audit(actor, actor_role, "USER_CREATED", email, {"role": role})
    return get_user(user_id)


def update_member(user_id: str, fields: dict, actor: str, actor_role: str) -> None:
    allowed = {"name", "role", "active"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if "role" in updates and updates["role"] not in ROLE_LABELS:
        raise ValueError("Rôle inconnu.")
    if not updates:
        return
    sets = ", ".join(f"{k} = ?" for k in updates)
    db.execute(f"UPDATE users SET {sets} WHERE id = ?", (*updates.values(), user_id))
    db.record_audit(actor, actor_role, "USER_UPDATED", user_id, updates)


def can(user: dict, page: str) -> bool:
    if not user:
        return False
    if page in ADMIN_ONLY and user["role"] != "admin":
        return False
    return page in PAGES.get(user["role"], [])


def role_label(role: str) -> str:
    return ROLE_LABELS.get(role, role)


def nav_items(user: dict) -> list[tuple[str, str, str]]:
    catalogue = [
        ("◫", "Tableau de bord", "dashboard"),
        ("⇄", "Transactions", "transactions"),
        ("◎", "Détection des fraudes", "detection"),
        ("△", "Alertes", "alerts"),
        ("⌕", "Investigations", "investigations"),
        ("◈", "Modèles ML", "models"),
        ("◉", "Surveillance", "monitoring"),
        ("♟", "Utilisateurs", "users"),
        ("≡", "Audit", "audit"),
        ("⚠", "Incidents", "incidents"),
        ("⚙", "Paramètres", "settings"),
    ]
    return [item for item in catalogue if can(user, item[2])]
