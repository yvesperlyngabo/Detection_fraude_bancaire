"""Page Incidents : gestion des incidents de sécurité."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, db, ml, services
from ui import theme


def render(ctx: dict) -> None:
    theme.page_header(
        "⚠", theme.t("incidents.eyebrow"), theme.t("page.incidents.title"),
        theme.t("page.incidents.subtitle"),
    )
    df = services.incidents_df()
    open_count = int((df["status"] != "CLOSED").sum()) if not df.empty else 0
    critical = int(((df["severity"] == "CRITICAL") & (df["status"] != "CLOSED")).sum()) \
        if not df.empty else 0
    mitigated = int((df["status"] == "MITIGATED").sum()) if not df.empty else 0
    theme.stat_grid([
        {"label": theme.t("incidents.open"), "value": open_count, "icon": "⚠",
         "accent": ml.RISK_COLORS["HIGH"], "delta": theme.t("incidents.delta_active")},
        {"label": theme.t("incidents.critical"), "value": critical, "icon": "🔴",
         "accent": ml.RISK_COLORS["CRITICAL"], "delta": theme.t("incidents.delta_escalate")},
        {"label": theme.t("incidents.mitigated"), "value": mitigated, "icon": "🛡",
         "accent": ml.RISK_COLORS["MEDIUM"], "delta": theme.t("incidents.delta_pending")},
        {"label": theme.t("incidents.closed"),
         "value": int((df["status"] == "CLOSED").sum()) if not df.empty else 0,
         "icon": "✓", "accent": ml.RISK_COLORS["LOW"],
         "delta": theme.t("incidents.delta_history")},
    ])

    can_manage = auth.has_perm(ctx["user"], "incidents.manage")
    if can_manage and st.button(theme.t("incidents.declare"), key="new_incident"):
        st.session_state["show_incident_form"] = not st.session_state.get(
            "show_incident_form", False)
    if can_manage and st.session_state.get("show_incident_form"):
        with st.form("incident_form"):
            c1, c2, c3 = st.columns([2, 1, 2])
            title = c1.text_input(theme.t("incidents.title"))
            severity = c2.selectbox(theme.t("incidents.severity"), ml.RISK_ORDER[::-1],
                                    format_func=theme.status_label)
            owner = c3.selectbox(
                theme.t("incidents.owner"),
                [u["email"] for u in auth.list_users(active_only=True)],
            )
            description = st.text_area(theme.t("incidents.description"))
            if st.form_submit_button(theme.t("incidents.create"), type="primary"):
                try:
                    services.create_incident(title, severity, description, owner,
                                             ctx["user"]["email"], ctx["role"])
                    st.session_state["show_incident_form"] = False
                    st.success(theme.t("incidents.declared"))
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    if df.empty:
        theme.empty(theme.t("incidents.no_incidents"))
        return

    labels = [f"{r['code']} · {r['title']}" for _, r in df.iterrows()]
    selected = st.selectbox(theme.t("incidents.select"), labels, key="incident_select")
    incident = df.iloc[labels.index(selected)].to_dict()

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(theme.risk_badge(incident["severity"]), unsafe_allow_html=True)
    c2.markdown(theme.badge(theme.status_label(incident["status"]),
                            incident["status"].lower()), unsafe_allow_html=True)
    c3.metric(theme.t("incidents.owner"), (incident["owner"] or "—").split("@")[0])
    c4.metric(theme.t("incidents.created"), incident["created_at"][:10])

    st.markdown(f"**{incident['code']} — {incident['title']}**")
    st.info(incident["description"] or theme.t("incidents.no_description"))
    st.caption(
        theme.t("incidents.updated_at", date=incident["updated_at"]) + " · "
        + theme.t("incidents.resolved_at", date=incident["resolved_at"] or "—")
    )

    if can_manage:
        with st.form(f"incident_status_{incident['id']}"):
            idx = services.INCIDENT_STATUSES.index(incident["status"])
            status = st.selectbox(
                theme.t("incidents.status_new"), services.INCIDENT_STATUSES, index=idx,
                format_func=theme.status_label,
            )
            note = st.text_area(theme.t("incidents.note"))
            confirm = st.checkbox(theme.t("incidents.confirm_close"),
                                  key=f"incident_confirm_{incident['id']}")
            if st.form_submit_button(theme.t("incidents.update"), type="primary"):
                if status == "CLOSED" and not confirm:
                    st.error(theme.t("incidents.close_required"))
                else:
                    services.update_incident(incident["id"], status,
                                             ctx["user"]["email"], ctx["role"], note)
                    st.success(theme.t("incidents.updated_ok"))
                    st.rerun()

    theme.section(theme.t("incidents.history"))
    logs = db.query_df(
        "SELECT ts, actor, action, details FROM audit_logs WHERE target = ? OR target = ? "
        "ORDER BY id DESC LIMIT 15",
        (incident["id"], incident["code"]),
    )
    if logs.empty:
        theme.empty(theme.t("incidents.audit_empty"))
    else:
        st.dataframe(logs, width="stretch", hide_index=True)

    theme.section(theme.t("incidents.all"))
    st.dataframe(
        pd.DataFrame({
            theme.t("incidents.code"): df["code"],
            theme.t("incidents.title"): df["title"],
            theme.t("incidents.severity"): df["severity"].map(theme.status_label),
            theme.t("common.status"): df["status"].map(theme.status_label),
            theme.t("incidents.owner"): df["owner"],
            theme.t("incidents.created"): df["created_at"],
            theme.t("incidents.resolved"): df["resolved_at"].fillna("—"),
        }),
        width="stretch", hide_index=True,
    )
