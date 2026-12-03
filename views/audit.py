"""Page Audit : journalisation immuable et traçabilité."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import db
from ui import theme


def render(ctx: dict) -> None:
    theme.page_header(
        "≡", theme.t("audit.eyebrow"), theme.t("page.audit.title"),
        theme.t("page.audit.subtitle"),
    )
    total = db.scalar("SELECT COUNT(*) FROM audit_logs")
    ok, count, anomaly = db.verify_audit_chain()
    last = db.query_df("SELECT ts FROM audit_logs ORDER BY id DESC LIMIT 1")
    sessions = db.scalar(
        "SELECT COUNT(*) FROM audit_logs WHERE action IN ('AUTH_LOGIN','AUTH_LOGOUT')"
    )
    theme.stat_grid([
        {"label": theme.t("audit.entries"), "value": f"{total:,}".replace(",", " "),
         "icon": "≡", "accent": theme.PRIMARY, "delta": theme.t("audit.delta_entries")},
        {"label": theme.t("audit.integrity"),
         "value": theme.t("audit.valid") if ok else theme.t("audit.compromised"),
         "icon": "🛡", "accent": "#22C55E" if ok else "#EF4444",
         "delta": anomaly or theme.t("audit.delta_valid")},
        {"label": theme.t("audit.last"),
         "value": last["ts"].iloc[0][11:16] if not last.empty else "—",
         "icon": "◷", "accent": theme.CYAN,
         "delta": last["ts"].iloc[0][:10] if not last.empty else ""},
        {"label": theme.t("audit.role_switches"), "value": sessions, "icon": "⇄",
         "accent": "#F59E0B", "delta": theme.t("audit.delta_role")},
    ])

    if not ok:
        st.error("⚠️ " + theme.t("audit.invalid", anomaly=anomaly))
    else:
        st.success(theme.t("audit.chain_ok"))

    if st.button(theme.t("audit.verify"), type="primary", key="audit_verify"):
        db.record_audit(ctx["user"]["email"], ctx["role"], "AUDIT_CHAIN_VERIFIED", "audit_logs",
                        {"entries": count, "result": "valid" if ok else "invalid"})
        st.rerun()

    with st.expander(theme.t("audit.filters"), expanded=True):
        c1, c2, c3 = st.columns(3)
        actors = db.query_df("SELECT DISTINCT actor FROM audit_logs ORDER BY actor")["actor"].tolist()
        actions = db.query_df("SELECT DISTINCT action FROM audit_logs ORDER BY action")["action"].tolist()
        actor = c1.selectbox(theme.t("audit.actor"), [theme.t("common.all")] + actors)
        action = c2.selectbox(theme.t("audit.action"), [theme.t("audit.all_actions")] + actions)
        days = c3.selectbox(
            theme.t("audit.period"), [7, 30, 90, 365], index=1,
            format_func=lambda d: theme.t("audit.days", days=d),
        )
    clauses = ["ts >= datetime('now', ?)"]
    params: list = [f"-{days} days"]
    if actor != theme.t("common.all"):
        clauses.append("actor = ?")
        params.append(actor)
    if action != theme.t("audit.all_actions"):
        clauses.append("action = ?")
        params.append(action)
    logs = db.query_df(
        f"SELECT id, ts, actor, role, action, target, details, ip, hash FROM audit_logs "
        f"WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT 1000", tuple(params)
    )
    if logs.empty:
        theme.empty(theme.t("audit.none"))
    else:
        st.dataframe(
            logs.assign(hash=logs["hash"].str[:16] + "…")[
                ["ts", "actor", "role", "action", "target", "details", "ip", "hash"]
            ],
            width="stretch", hide_index=True, height=420,
            column_config={"hash": theme.t("audit.hash")},
        )
    st.caption(theme.t("audit.note"))
