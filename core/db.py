"""Socle de persistance SQLite pour FraudGuard AI.

Toutes les écritures passent par ce module. Le journal d'audit est une chaîne de
hachés (chaque entrée contient le hash de la précédente), ce qui permet de détecter
toute modification ou suppression a posteriori.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.environ.get("FRAUDGUARD_DB", os.path.join(DB_DIR, "fraudguard.db"))
GENESIS = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_login TEXT,
    password_hash TEXT,
    mfa_secret TEXT,
    mfa_enrolled INTEGER NOT NULL DEFAULT 0,
    mfa_required INTEGER NOT NULL DEFAULT 0,
    mfa_last_step INTEGER,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    locale TEXT NOT NULL DEFAULT 'fr',
    theme TEXT NOT NULL DEFAULT 'dark',
    density TEXT NOT NULL DEFAULT 'comfortable',
    high_contrast INTEGER NOT NULL DEFAULT 0,
    reduced_motion INTEGER NOT NULL DEFAULT 0,
    large_text INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,
    external_id TEXT UNIQUE NOT NULL,
    channel TEXT NOT NULL,
    amount REAL NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    score REAL NOT NULL,
    probability REAL NOT NULL,
    risk_level TEXT NOT NULL,
    decision TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    explanation_ref TEXT NOT NULL,
    features_json TEXT NOT NULL,
    preview_json TEXT NOT NULL,
    source_hash TEXT,
    import_batch_id TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(occurred_at);
CREATE INDEX IF NOT EXISTS idx_tx_channel ON transactions(channel);
CREATE INDEX IF NOT EXISTS idx_tx_risk ON transactions(risk_level);
CREATE INDEX IF NOT EXISTS idx_tx_decision ON transactions(decision);

CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    code TEXT UNIQUE NOT NULL,
    transaction_id TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    assigned_to TEXT,
    title TEXT NOT NULL,
    description TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_events (
    id TEXT PRIMARY KEY,
    alert_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS investigations (
    id TEXT PRIMARY KEY,
    code TEXT UNIQUE NOT NULL,
    alert_id TEXT,
    transaction_id TEXT NOT NULL,
    status TEXT NOT NULL,
    classification TEXT NOT NULL,
    assigned_to TEXT,
    conclusion TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS investigation_notes (
    id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    channel TEXT NOT NULL,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    roc_auc REAL NOT NULL,
    auc_pr REAL NOT NULL,
    precision_score REAL NOT NULL,
    recall_score REAL NOT NULL,
    f1_score REAL NOT NULL,
    threshold_f1 REAL NOT NULL,
    threshold_f2 REAL NOT NULL,
    trained_at TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 0,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    role TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT,
    details TEXT,
    ip TEXT,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notifications (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT,
    level TEXT NOT NULL DEFAULT 'info',
    read INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    code TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL,
    owner TEXT,
    description TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    token_hash TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    ip TEXT,
    user_agent TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);

CREATE TABLE IF NOT EXISTS saved_views (
    id TEXT PRIMARY KEY,
    owner_email TEXT NOT NULL,
    name TEXT NOT NULL,
    page TEXT NOT NULL,
    filters_json TEXT NOT NULL,
    is_shared INTEGER NOT NULL DEFAULT 0,
    role_scope TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_views_page ON saved_views(page, owner_email);

CREATE TABLE IF NOT EXISTS import_batches (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    channel TEXT NOT NULL,
    actor TEXT NOT NULL,
    total_rows INTEGER NOT NULL DEFAULT 0,
    inserted INTEGER NOT NULL DEFAULT 0,
    duplicates INTEGER NOT NULL DEFAULT 0,
    rejected INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'COMPLETED',
    errors_json TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS password_resets (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL,
    requested_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    handled_by TEXT,
    handled_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_resets_email ON password_resets(email, requested_at);

CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
CREATE INDEX IF NOT EXISTS idx_alerts_priority ON alerts(priority);
CREATE INDEX IF NOT EXISTS idx_inv_status ON investigations(status);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_logs(ts);
CREATE INDEX IF NOT EXISTS idx_notifications_email ON notifications(email, read);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def new_id(prefix: str = "") -> str:
    return (prefix + uuid.uuid4().hex[:12]).upper() if prefix else uuid.uuid4().hex


def connect() -> sqlite3.Connection:
    directory = os.path.dirname(DB_PATH)
    if directory:
        os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


# Colonnes ajoutées après la première version du schéma. `migrate()` les crée
# sur les bases existantes sans perte de données.
_USER_COLUMNS = {
    "password_hash": "TEXT",
    "mfa_secret": "TEXT",
    "mfa_enrolled": "INTEGER NOT NULL DEFAULT 0",
    "mfa_required": "INTEGER NOT NULL DEFAULT 0",
    "mfa_last_step": "INTEGER",
    "failed_attempts": "INTEGER NOT NULL DEFAULT 0",
    "locked_until": "TEXT",
    "locale": "TEXT NOT NULL DEFAULT 'fr'",
    "theme": "TEXT NOT NULL DEFAULT 'dark'",
    "density": "TEXT NOT NULL DEFAULT 'comfortable'",
    "high_contrast": "INTEGER NOT NULL DEFAULT 0",
    "reduced_motion": "INTEGER NOT NULL DEFAULT 0",
    "large_text": "INTEGER NOT NULL DEFAULT 0",
    "updated_at": "TEXT",
}
_TX_COLUMNS = {"source_hash": "TEXT", "import_batch_id": "TEXT"}
_VIEW_COLUMNS = {"role_scope": "TEXT"}


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def migrate() -> None:
    with connect() as conn:
        user_cols = _table_columns(conn, "users")
        for name, ddl in _USER_COLUMNS.items():
            if name not in user_cols:
                conn.execute(f"ALTER TABLE users ADD COLUMN {name} {ddl}")
        tx_cols = _table_columns(conn, "transactions")
        for name, ddl in _TX_COLUMNS.items():
            if name not in tx_cols:
                conn.execute(f"ALTER TABLE transactions ADD COLUMN {name} {ddl}")
        # L'index dépend de `source_hash` : il est créé après la migration, sinon
        # `executescript` échoue sur une base antérieure à cette colonne.
        if "source_hash" in _table_columns(conn, "transactions"):
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_tx_source_hash "
                "ON transactions(source_hash) WHERE source_hash IS NOT NULL"
            )
        view_cols = _table_columns(conn, "saved_views")
        for name, ddl in _VIEW_COLUMNS.items():
            if name not in view_cols:
                conn.execute(f"ALTER TABLE saved_views ADD COLUMN {name} {ddl}")
        conn.commit()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        conn.commit()
    migrate()


def execute(sql: str, params: tuple = ()) -> int:
    with connect() as conn:
        cur = conn.execute(sql, params)
        conn.commit()
        return cur.lastrowid


def executemany(sql: str, rows: list[tuple]) -> None:
    with connect() as conn:
        conn.executemany(sql, rows)
        conn.commit()


def query_df(sql: str, params: tuple = ()) -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def query_all(sql: str, params: tuple = ()) -> list[dict]:
    with connect() as conn:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def query_one(sql: str, params: tuple = ()):
    with connect() as conn:
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row else None


def scalar(sql: str, params: tuple = (), default=0):
    with connect() as conn:
        row = conn.execute(sql, params).fetchone()
        return row[0] if row and row[0] is not None else default


def get_setting(key: str, default: str = "") -> str:
    value = scalar("SELECT value FROM settings WHERE key = ?", (key,), None)
    return default if value is None else str(value)


def set_setting(key: str, value: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )
        conn.commit()


def record_audit(actor: str, role: str, action: str, target: str = "",
                 details: dict | str | None = None, ip: str = "127.0.0.1") -> None:
    """Ajoute une entrée immuable (chaîne de hachés) au journal d'audit."""
    details_txt = json.dumps(details, ensure_ascii=False, sort_keys=True) if isinstance(details, dict) else (details or "")
    # Les secrets ne doivent jamais entrer dans le journal.
    for secret in ("password", "mot_de_passe", "token", "secret"):
        if secret in details_txt.lower():
            details_txt = "[contenu masqué : donnée sensible]"
            break
    ts = now()
    with connect() as conn:
        prev = conn.execute("SELECT hash FROM audit_logs ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = prev["hash"] if prev else GENESIS
        payload = f"{ts}|{actor}|{role}|{action}|{target}|{details_txt}|{ip}|{prev_hash}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        conn.execute(
            "INSERT INTO audit_logs(ts, actor, role, action, target, details, ip, prev_hash, hash) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (ts, actor, role, action, target, details_txt, ip, prev_hash, digest),
        )
        conn.commit()


def verify_audit_chain() -> tuple[bool, int, str | None]:
    """Recalcule la chaîne complète et retourne (valide, nb_entrées, première anomalie)."""
    with connect() as conn:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY id").fetchall()
    prev_hash = GENESIS
    for row in rows:
        payload = (
            f"{row['ts']}|{row['actor']}|{row['role']}|{row['action']}|{row['target']}|"
            f"{row['details']}|{row['ip']}|{prev_hash}"
        )
        expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if row["prev_hash"] != prev_hash or row["hash"] != expected:
            return False, len(rows), f"Anomalie détectée sur l'entrée #{row['id']}"
        prev_hash = row["hash"]
    return True, len(rows), None


def notify(email: str, title: str, message: str = "", level: str = "info") -> None:
    execute(
        "INSERT INTO notifications(id, email, title, message, level, read, created_at) "
        "VALUES(?,?,?,?,?,0,?)",
        (new_id("NTF-"), email, title, message, level, now()),
    )
