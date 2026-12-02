"""Page Audit : journalisation immuable et traçabilité."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import db
from ui import theme


def render(ctx: dict) -> None:
    theme.page_header(
        "≡", "Traçabilité", "Audit & journalisation",
        "Historique des actions sensibles, protégé par une chaîne de hachés SHA-256.",
    )
    total = db.scalar("SELECT COUNT(*) FROM audit_logs")
    ok, count, anomaly = db.verify_audit_chain()
    last = db.query_df("SELECT ts FROM audit_logs ORDER BY id DESC LIMIT 1")
    role_switches = db.scalar("SELECT COUNT(*) FROM audit_logs WHERE action = 'ROLE_SWITCHED'")
    theme.stat_grid([
        {"label": "Entrées d'audit", "value": f"{total:,}".replace(",", " "), "icon": "≡",
         "accent": theme.PRIMARY, "delta": "Ajout uniquement, aucune suppression"},
        {"label": "Intégrité de la chaîne", "value": "Valide" if ok else "Compromise", "icon": "🛡",
         "accent": "#22C55E" if ok else "#EF4444",
         "delta": anomaly or "Toutes les empreintes sont cohérentes"},
        {"label": "Dernière entrée", "value": last["ts"].iloc[0][11:16] if not last.empty else "—",
         "icon": "◷", "accent": theme.CYAN, "delta": last["ts"].iloc[0][:10] if not last.empty else ""},
        {"label": "Changements de rôle", "value": role_switches, "icon": "⇄",
         "accent": "#F59E0B", "delta": "Sessions de démonstration"},
    ])

    if not ok:
        st.error(f"⚠️ {anomaly}. Le journal a peut-être été modifié hors application.")
    else:
        st.success("Chaîne d'audit vérifiée : chaque entrée référence le hash de la précédente.")

    if st.button("Vérifier l'intégrité maintenant", type="primary", key="audit_verify"):
        db.record_audit(ctx["user"]["email"], ctx["role"], "AUDIT_CHAIN_VERIFIED", "audit_logs",
                        {"entries": count, "result": "valid" if ok else "invalid"})
        st.rerun()

    with st.expander("Filtres", expanded=True):
        c1, c2, c3 = st.columns(3)
        actors = db.query_df("SELECT DISTINCT actor FROM audit_logs ORDER BY actor")["actor"].tolist()
        actions = db.query_df("SELECT DISTINCT action FROM audit_logs ORDER BY action")["action"].tolist()
        actor = c1.selectbox("Acteur", ["Tous"] + actors)
        action = c2.selectbox("Action", ["Toutes"] + actions)
        days = c3.selectbox("Période", [7, 30, 90, 365], index=1,
                            format_func=lambda d: f"{d} derniers jours")
    clauses = ["ts >= datetime('now', ?)"]
    params: list = [f"-{days} days"]
    if actor != "Tous":
        clauses.append("actor = ?")
        params.append(actor)
    if action != "Toutes":
        clauses.append("action = ?")
        params.append(action)
    logs = db.query_df(
        f"SELECT id, ts, actor, role, action, target, details, ip, hash FROM audit_logs "
        f"WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT 1000", tuple(params)
    )
    if logs.empty:
        theme.empty("Aucune entrée pour ces filtres.")
    else:
        st.dataframe(
            logs.assign(hash=logs["hash"].str[:16] + "…")[
                ["ts", "actor", "role", "action", "target", "details", "ip", "hash"]
            ],
            width="stretch", hide_index=True, height=420,
            column_config={"hash": "Empreinte (tronquée)"},
        )
    st.caption(
        "Les secrets, mots de passe et données personnelles brutes sont exclus du journal. "
        "Le journal n'expose aucune fonction de modification ou de suppression."
    )
