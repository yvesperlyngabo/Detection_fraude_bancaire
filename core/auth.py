"""Authentification, MFA, sessions et contrôle d'accès par rôle.

Trois rôles sont exposés : `admin`, `analyst` et `viewer`. Les contrôles sont
appliqués côté serveur à chaque exécution du script Streamlit : masquer un module
dans l'interface ne suffit pas, `auth.can()` et `auth.has_perm()` sont revérifiés.
Aucun mot de passe ni jeton brut n'est journalisé.

Seul le compte administrateur historique est créé automatiquement (identifiants
fournis par le porteur du projet). Les comptes analyste et observateur doivent être
créés par un administrateur depuis l'interface : aucune adresse de démonstration
n'est provisionnée et aucun mot de passe universel n'est attribué.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from core import db, i18n, security

ADMIN_EMAIL = "yvesperlyngabo@fraudguard.local"
ADMIN_INITIAL_PASSWORD = "admin"

ROLE_LABELS = {
    "admin": "Administrateur",
    "analyst": "Analyste fraude",
    "viewer": "Observateur",
}

PAGES = {
    "admin": [
        "dashboard", "transactions", "detection", "alerts", "investigations",
        "models", "monitoring", "users", "audit", "incidents", "settings",
    ],
    "analyst": [
        "dashboard", "transactions", "detection", "alerts", "investigations",
        "models", "monitoring", "incidents", "settings",
    ],
    "viewer": ["dashboard", "monitoring", "settings"],
}

ADMIN_ONLY = {"users", "audit"}
LEGACY_ROLE_MAP = {"investigator": "analyst", "auditor": "viewer", "user": "viewer"}

PERMISSIONS = {
    "admin": {"*"},
    "analyst": {
        "transactions.read", "transactions.import", "transactions.export",
        "detection.run", "alerts.manage", "alerts.export",
        "investigations.manage", "investigations.export",
        "models.read", "monitoring.read", "monitoring.check", "incidents.manage",
        "settings.self", "search.global",
    },
    "viewer": {
        "dashboard.read", "monitoring.read", "models.read",
        "settings.self", "search.global",
    },
}

# Compte administrateur historique à conserver. Aucun autre compte n'est créé.
DEFAULT_USERS = [
    {
        "email": ADMIN_EMAIL,
        "name": "Yves Perly Ngabo",
        "role": "admin",
        "password": ADMIN_INITIAL_PASSWORD,
        "mfa_required": 1,
        "active": 1,
    },
]

# Anciens comptes de démonstration : conservés pour la traçabilité de l'annuaire,
# mais désactivés et sans mot de passe utilisable.
LEGACY_EMAILS = {
    "admin@fraudguard.ai",
    "analyst@fraudguard.ai",
    "investigator@fraudguard.ai",
    "auditor@fraudguard.ai",
    "viewer@fraudguard.ai",
}

SESSION_KEY = "fg_session_token"
_PENDING_KEY = "fg_pending_user"
_PENDING_MFA = "fg_pending_mfa"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ts(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Annuaire
# ---------------------------------------------------------------------------
def _update_fields(user_id: str, fields: dict) -> None:
    if not fields:
        return
    fields = dict(fields)
    fields.setdefault("updated_at", db.now())
    sets = ", ".join(f"{key} = ?" for key in fields)
    db.execute(f"UPDATE users SET {sets} WHERE id = ?", (*fields.values(), user_id))


def seed_users() -> None:
    """Garantit l'existence du compte administrateur, sans écraser son mot de passe."""
    for spec in DEFAULT_USERS:
        existing = get_user_by_email(spec["email"])
        if existing:
            updates = {}
            if existing["role"] != "admin":
                updates["role"] = "admin"
            if not existing.get("password_hash"):
                updates["password_hash"] = security.hash_password(spec["password"])
            if not existing.get("active"):
                updates["active"] = 1
            if not existing.get("mfa_required"):
                updates["mfa_required"] = 1
            if updates:
                _update_fields(existing["id"], updates)
            continue
        db.execute(
            "INSERT INTO users(id, email, name, role, active, created_at, password_hash, "
            "mfa_required, locale, theme, density, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                db.new_id("USR-"), spec["email"].lower(), spec["name"], spec["role"],
                spec["active"], db.now(), security.hash_password(spec["password"]),
                spec["mfa_required"], "fr", "dark", "comfortable", db.now(),
            ),
        )

    # Les anciens comptes de démonstration ne doivent plus permettre de connexion.
    for email in LEGACY_EMAILS:
        existing = get_user_by_email(email)
        if not existing:
            continue
        updates = {"active": 0}
        mapped = LEGACY_ROLE_MAP.get(existing["role"])
        if mapped and mapped != existing["role"]:
            updates["role"] = mapped
        if existing.get("password_hash"):
            updates["password_hash"] = None
        if existing.get("mfa_secret"):
            updates["mfa_secret"] = None
            updates["mfa_enrolled"] = 0
        _update_fields(existing["id"], updates)


def list_users(active_only: bool = False) -> list[dict]:
    sql = "SELECT * FROM users"
    if active_only:
        sql += " WHERE active = 1"
    sql += " ORDER BY CASE role WHEN 'admin' THEN 0 WHEN 'analyst' THEN 1 ELSE 2 END, name"
    return db.query_all(sql)


def get_user(user_id: str):
    return db.query_one("SELECT * FROM users WHERE id = ?", (user_id,))


def get_user_by_email(email: str):
    return db.query_one("SELECT * FROM users WHERE email = ?", ((email or "").strip().lower(),))


def users_by_role(*roles: str) -> list[dict]:
    roles = tuple(LEGACY_ROLE_MAP.get(r, r) for r in roles)
    if not roles:
        return list_users(active_only=True)
    placeholders = ",".join("?" * len(roles))
    return db.query_all(
        f"SELECT * FROM users WHERE active = 1 AND role IN ({placeholders}) ORDER BY name",
        roles,
    )


def create_member(email: str, name: str, role: str, password: str,
                  actor: str, actor_role: str, mfa_required: bool = False) -> dict:
    email = (email or "").strip().lower()
    name = (name or "").strip()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("Adresse e-mail invalide.")
    if not name:
        raise ValueError("Le nom est obligatoire.")
    role = LEGACY_ROLE_MAP.get(role, role)
    if role not in ROLE_LABELS:
        raise ValueError("Rôle inconnu.")
    errors = security.password_policy_errors(password)
    if errors:
        raise ValueError("Mot de passe trop faible : " + ", ".join(errors) + ".")
    if get_user_by_email(email):
        raise ValueError("Cette adresse e-mail existe déjà.")
    user_id = db.new_id("USR-")
    db.execute(
        "INSERT INTO users(id, email, name, role, active, created_at, password_hash, "
        "mfa_required, locale, theme, density, updated_at) VALUES(?,?,?,?,1,?,?,?,?,?,?,?)",
        (
            user_id, email, name, role, db.now(), security.hash_password(password),
            1 if (mfa_required or role == "admin") else 0, "fr", "dark", "comfortable", db.now(),
        ),
    )
    db.record_audit(actor, actor_role, "USER_CREATED", email, {"role": role})
    return get_user(user_id)


def update_member(user_id: str, fields: dict, actor: str, actor_role: str) -> None:
    allowed = {"name", "role", "active", "mfa_required", "locale"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if "role" in updates:
        updates["role"] = LEGACY_ROLE_MAP.get(updates["role"], updates["role"])
        if updates["role"] not in ROLE_LABELS:
            raise ValueError("Rôle inconnu.")
    if "active" in updates:
        updates["active"] = int(bool(updates["active"]))
    if not updates:
        return
    target = get_user(user_id)
    if not target:
        raise ValueError("Utilisateur inconnu.")
    if updates.get("role") and target["role"] == "admin" and updates["role"] != "admin":
        admins = db.scalar("SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1")
        if admins <= 1:
            raise ValueError("Impossible de retirer le dernier administrateur actif.")
    if updates.get("active") == 0 and target["role"] == "admin":
        admins = db.scalar("SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1")
        if admins <= 1:
            raise ValueError("Impossible de désactiver le dernier administrateur actif.")
    _update_fields(user_id, updates)
    db.record_audit(actor, actor_role, "USER_UPDATED", user_id,
                    {k: v for k, v in updates.items() if k not in {"password_hash", "mfa_secret"}})


def update_preferences(user_id: str, fields: dict) -> None:
    allowed = {"locale", "theme", "density", "high_contrast", "reduced_motion", "large_text"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if updates:
        _update_fields(user_id, updates)


def reset_password(user_id: str, new_password: str, actor: str, actor_role: str) -> None:
    errors = security.password_policy_errors(new_password)
    if errors:
        raise ValueError("Mot de passe trop faible : " + ", ".join(errors) + ".")
    _update_fields(user_id, {
        "password_hash": security.hash_password(new_password),
        "failed_attempts": 0,
        "locked_until": None,
    })
    revoke_user_sessions(user_id)
    db.record_audit(actor, actor_role, "PASSWORD_RESET", user_id, {"by_admin": True})


def reset_mfa(user_id: str, actor: str, actor_role: str) -> None:
    _update_fields(user_id, {"mfa_secret": None, "mfa_enrolled": 0, "mfa_last_step": None})
    db.record_audit(actor, actor_role, "MFA_RESET", user_id, {})


def request_password_reset(email: str) -> None:
    """Enregistre une demande générique sans révéler l'existence du compte."""
    email = (email or "").strip().lower()
    if email and get_user_by_email(email):
        db.execute(
            "INSERT INTO password_resets(id, email, requested_at, status) VALUES(?,?,?,?)",
            (db.new_id("RST-"), email, db.now(), "PENDING"),
        )
        for admin in users_by_role("admin"):
            db.notify(admin["email"], "Demande de réinitialisation",
                      f"Une demande a été enregistrée pour {email}.", "warning")
        db.record_audit("anonymous", "anonymous", "PASSWORD_RESET_REQUESTED", email, {})


# ---------------------------------------------------------------------------
# Authentification
# ---------------------------------------------------------------------------
def _locked(user: dict) -> bool:
    locked_until = user.get("locked_until")
    if not locked_until:
        return False
    try:
        return datetime.strptime(locked_until, "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc) > _utcnow()
    except ValueError:
        return False


def authenticate(email: str, password: str, ip: str = "") -> dict:
    """Vérifie les identifiants. Retourne un résultat sans fuite de détail technique."""
    user = get_user_by_email(email)
    if not user:
        db.record_audit("anonymous", "anonymous", "AUTH_FAILED", "unknown", {"reason": "unknown"})
        return {"ok": False, "reason": "invalid"}
    if not user.get("active"):
        return {"ok": False, "reason": "inactive"}
    if _locked(user):
        return {"ok": False, "reason": "locked"}
    if not security.verify_password(password, user.get("password_hash")):
        attempts = int(user.get("failed_attempts") or 0) + 1
        fields = {"failed_attempts": attempts}
        if attempts >= security.MAX_FAILED_ATTEMPTS:
            fields["locked_until"] = _ts(_utcnow() + timedelta(minutes=security.LOCK_MINUTES))
            fields["failed_attempts"] = 0
        _update_fields(user["id"], fields)
        db.record_audit(user["email"], user["role"], "AUTH_FAILED", user["email"],
                        {"attempts": attempts, "ip": ip})
        return {"ok": False, "reason": "invalid"}

    _update_fields(user["id"], {
        "failed_attempts": 0, "locked_until": None, "last_login": db.now(),
    })
    user = get_user(user["id"])
    db.record_audit(user["email"], user["role"], "AUTH_PASSWORD_OK", user["email"], {"ip": ip})
    return {"ok": True, "user": user}


def mfa_required(user: dict) -> bool:
    return bool(user.get("mfa_enrolled") or user.get("mfa_required") or user.get("role") == "admin")


def begin_mfa_enrollment(user: dict) -> str:
    return security.generate_totp_secret()


def confirm_mfa_enrollment(user: dict, secret: str, code: str, ip: str = "") -> bool:
    ok, step = security.verify_totp(secret, code)
    if not ok:
        db.record_audit(user["email"], user["role"], "MFA_ENROLL_FAILED", user["email"], {"ip": ip})
        return False
    _update_fields(user["id"], {
        "mfa_secret": secret, "mfa_enrolled": 1, "mfa_required": 1, "mfa_last_step": step,
    })
    db.record_audit(user["email"], user["role"], "MFA_ENROLLED", user["email"], {"ip": ip})
    return True


def verify_mfa(user: dict, code: str, ip: str = "") -> bool:
    secret = user.get("mfa_secret")
    if not secret:
        return False
    ok, step = security.verify_totp(secret, code, last_step=user.get("mfa_last_step"))
    if not ok:
        db.record_audit(user["email"], user["role"], "MFA_FAILED", user["email"], {"ip": ip})
        return False
    _update_fields(user["id"], {"mfa_last_step": step})
    db.record_audit(user["email"], user["role"], "MFA_OK", user["email"], {"ip": ip})
    return True


def change_password(user: dict, current: str, new: str, confirm: str) -> tuple[bool, str]:
    if not security.verify_password(current, user.get("password_hash")):
        return False, "Mot de passe actuel incorrect."
    if new != confirm:
        return False, "Les deux mots de passe ne correspondent pas."
    errors = security.password_policy_errors(new)
    if errors:
        return False, "Mot de passe trop faible : " + ", ".join(errors) + "."
    _update_fields(user["id"], {"password_hash": security.hash_password(new)})
    db.record_audit(user["email"], user["role"], "PASSWORD_CHANGED", user["email"], {})
    return True, "Mot de passe mis à jour."


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
def create_session(user: dict, ip: str = "", user_agent: str = "") -> str:
    token = security.new_session_token()
    now = _utcnow()
    db.execute("DELETE FROM sessions WHERE expires_at <= ?", (db.now(),))
    db.execute(
        "INSERT INTO sessions(id, user_id, token_hash, created_at, last_seen, expires_at, ip, user_agent) "
        "VALUES(?,?,?,?,?,?,?,?)",
        (db.new_id("SES-"), user["id"], security.token_hash(token), _ts(now), _ts(now),
         _ts(now + timedelta(hours=security.SESSION_HOURS)), ip, (user_agent or "")[:250]),
    )
    db.record_audit(user["email"], user["role"], "AUTH_LOGIN", user["email"], {"ip": ip})
    return token


def validate_session(token: str | None):
    if not token:
        return None
    row = db.query_one(
        """SELECT u.*, s.id AS _session_id, s.expires_at AS _expires
           FROM sessions s JOIN users u ON u.id = s.user_id
           WHERE s.token_hash = ?""",
        (security.token_hash(token),),
    )
    if not row:
        return None
    if row.get("_expires", "") <= db.now():
        db.execute("DELETE FROM sessions WHERE id = ?", (row["_session_id"],))
        return None
    if not row.get("active"):
        return None
    db.execute("UPDATE sessions SET last_seen = ? WHERE id = ?", (db.now(), row["_session_id"]))
    row.pop("_session_id", None)
    row.pop("_expires", None)
    return row


def revoke_session(token: str | None, actor: str = "", role: str = "") -> None:
    if not token:
        return
    db.execute("DELETE FROM sessions WHERE token_hash = ?", (security.token_hash(token),))
    if actor:
        db.record_audit(actor, role or "unknown", "AUTH_LOGOUT", actor, {})


def revoke_user_sessions(user_id: str, keep_token: str | None = None) -> None:
    if keep_token:
        db.execute(
            "DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
            (user_id, security.token_hash(keep_token)),
        )
    else:
        db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def active_sessions(user_id: str) -> list[dict]:
    return db.query_all(
        "SELECT id, created_at, last_seen, expires_at, ip FROM sessions "
        "WHERE user_id = ? AND expires_at > ? ORDER BY last_seen DESC",
        (user_id, db.now()),
    )


# ---------------------------------------------------------------------------
# Session Streamlit courante
# ---------------------------------------------------------------------------
def _session_state():
    try:
        import streamlit as st
        return st.session_state
    except Exception:  # pragma: no cover - hors contexte Streamlit
        return None


def current_user():
    state = _session_state()
    if state is None:
        return None
    token = state.get(SESSION_KEY)
    user = validate_session(token)
    if not user and token:
        try:
            state.pop(SESSION_KEY, None)
        except Exception:
            pass
    return user


def set_session(token: str) -> None:
    state = _session_state()
    if state is not None:
        state[SESSION_KEY] = token


def clear_session() -> None:
    state = _session_state()
    if state is not None:
        for key in (SESSION_KEY, _PENDING_KEY, _PENDING_MFA):
            state.pop(key, None)


def set_pending_user(user_id: str) -> None:
    state = _session_state()
    if state is not None:
        state[_PENDING_KEY] = user_id


def pending_user():
    state = _session_state()
    if state is None:
        return None
    user_id = state.get(_PENDING_KEY)
    return get_user(user_id) if user_id else None


def clear_pending() -> None:
    state = _session_state()
    if state is not None:
        state.pop(_PENDING_KEY, None)
        state.pop(_PENDING_MFA, None)


# ---------------------------------------------------------------------------
# Autorisations
# ---------------------------------------------------------------------------
def can(user: dict, page: str) -> bool:
    if not user or not user.get("active"):
        return False
    role = LEGACY_ROLE_MAP.get(user.get("role"), user.get("role"))
    if page in ADMIN_ONLY and role != "admin":
        return False
    return page in PAGES.get(role, [])


def has_perm(user: dict, permission: str) -> bool:
    if not user or not user.get("active"):
        return False
    role = LEGACY_ROLE_MAP.get(user.get("role"), user.get("role"))
    perms = PERMISSIONS.get(role, set())
    return "*" in perms or permission in perms


def role_label(role: str, lang: str = "fr") -> str:
    value = LEGACY_ROLE_MAP.get(role, role)
    return i18n.role_label(value, lang) if value in ROLE_LABELS else str(role)


def nav_items(user: dict, lang: str = "fr") -> list[tuple[str, str, str]]:
    catalogue = [
        ("◫", "dashboard"),
        ("⇄", "transactions"),
        ("◎", "detection"),
        ("△", "alerts"),
        ("⌕", "investigations"),
        ("◈", "models"),
        ("◉", "monitoring"),
        ("♟", "users"),
        ("≡", "audit"),
        ("⚠", "incidents"),
        ("⚙", "settings"),
    ]
    return [
        (icon, i18n.t(f"nav.{key}", lang), key)
        for icon, key in catalogue if can(user, key)
    ]


__all__ = [
    "ADMIN_EMAIL", "ROLE_LABELS", "PAGES", "ADMIN_ONLY", "DEFAULT_USERS",
    "seed_users", "list_users", "get_user", "get_user_by_email", "users_by_role",
    "create_member", "update_member", "update_preferences", "reset_password", "reset_mfa",
    "request_password_reset", "authenticate", "mfa_required",
    "begin_mfa_enrollment", "confirm_mfa_enrollment", "verify_mfa",
    "change_password", "create_session", "validate_session", "revoke_session",
    "revoke_user_sessions", "active_sessions", "current_user", "set_session",
    "clear_session", "set_pending_user", "pending_user", "clear_pending",
    "can", "has_perm", "role_label", "nav_items",
]
