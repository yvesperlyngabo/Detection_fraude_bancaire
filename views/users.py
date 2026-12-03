"""Page Utilisateurs : annuaire, rôles, MFA et administration des comptes."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, db, ml, services
from ui import components, theme

ROLE_KEYS = ["admin", "analyst", "viewer"]


def _role_label(role: str) -> str:
    return auth.role_label(role, theme.lang())


def render(ctx: dict) -> None:
    if not auth.has_perm(ctx["user"], "users.manage"):
        components.access_denied()
        return
    theme.page_header(
        "♟", theme.t("nav.users"), theme.t("page.users.title"),
        theme.t("page.users.subtitle"),
    )
    users = auth.list_users()
    df = pd.DataFrame(users)
    active = int(df["active"].sum()) if not df.empty else 0
    admins = int(((df["role"] == "admin") & (df["active"] == 1)).sum()) if not df.empty else 0
    analysts = int(((df["role"] == "analyst") & (df["active"] == 1)).sum()) if not df.empty else 0

    theme.stat_grid([
        {"label": theme.t("users.members"), "value": len(df), "icon": "♟",
         "accent": theme.PRIMARY, "delta": theme.t("nav.users")},
        {"label": theme.t("users.active"), "value": active, "icon": "✓",
         "accent": ml.RISK_COLORS["LOW"], "delta": theme.t("common.active")},
        {"label": theme.t("users.admins"), "value": admins, "icon": "🛡",
         "accent": ml.RISK_COLORS["MEDIUM"], "delta": theme.t("role.admin")},
        {"label": theme.t("users.analysts"), "value": analysts, "icon": "⌕",
         "accent": ml.RISK_COLORS["HIGH"], "delta": theme.t("role.analyst")},
    ])

    if df.empty:
        theme.empty(theme.t("common.no_data"))
        return

    table = pd.DataFrame({
        theme.t("common.name"): df["name"],
        theme.t("common.email"): df["email"],
        theme.t("common.role"): df["role"].map(_role_label),
        theme.t("common.active"): df["active"].map(
            {1: theme.t("common.yes"), 0: theme.t("common.no")}),
        theme.t("users.mfa"): df["mfa_enrolled"].map(
            {1: theme.t("settings.mfa_enabled"), 0: theme.t("settings.mfa_disabled")}),
        theme.t("users.created"): df["created_at"],
        theme.t("users.last_login"): df["last_login"].fillna("—"),
    })
    st.dataframe(table, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        theme.section(theme.t("users.add"))
        st.caption(theme.t("users.password_hint"))
        with st.form("add_member"):
            name = st.text_input(theme.t("users.name"))
            email = st.text_input(theme.t("users.email_label"))
            role = st.selectbox(
                theme.t("users.role_label"), ROLE_KEYS,
                format_func=_role_label, key="new_member_role",
            )
            password = st.text_input(theme.t("users.password"), type="password")
            mfa_required = st.checkbox(theme.t("users.mfa_required"))
            if st.form_submit_button(theme.t("users.create"), type="primary"):
                try:
                    auth.create_member(
                        email, name, role, password, ctx["user"]["email"], ctx["role"],
                        mfa_required=mfa_required,
                    )
                    st.success(theme.t("users.created_ok"))
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with c2:
        theme.section(theme.t("users.edit"))
        labels = [f"{u['name']} · {u['email']}" for u in users]
        selected = st.selectbox(theme.t("users.select"), labels, key="member_select")
        member = users[labels.index(selected)]
        with st.form("edit_member"):
            new_name = st.text_input(theme.t("users.name"), value=member["name"])
            new_role = st.selectbox(
                theme.t("users.role_label"), ROLE_KEYS,
                index=ROLE_KEYS.index(auth.LEGACY_ROLE_MAP.get(member["role"], member["role"]))
                if auth.LEGACY_ROLE_MAP.get(member["role"], member["role"]) in ROLE_KEYS else 0,
                format_func=_role_label,
            )
            is_active = st.checkbox(theme.t("common.active"), value=bool(member["active"]))
            mfa_required = st.checkbox(theme.t("users.mfa_required"),
                                       value=bool(member["mfa_required"]))
            if st.form_submit_button(theme.t("users.update"), type="primary"):
                try:
                    auth.update_member(
                        member["id"],
                        {"name": new_name, "role": new_role, "active": int(is_active),
                         "mfa_required": int(mfa_required)},
                        ctx["user"]["email"], ctx["role"],
                    )
                    st.success(theme.t("users.updated_ok"))
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        theme.section(theme.t("users.reset_password_for"))
        with st.form("reset_member_password"):
            new_password = st.text_input(theme.t("users.new_password"), type="password")
            if st.form_submit_button(theme.t("users.reset_password_for")):
                try:
                    auth.reset_password(
                        member["id"], new_password, ctx["user"]["email"], ctx["role"])
                    st.success(theme.t("users.password_reset_ok"))
                except ValueError as exc:
                    st.error(str(exc))

        confirm_mfa = st.checkbox(theme.t("users.mfa_reset_confirm"),
                                  key=f"reset_mfa_confirm_{member['id']}")
        if st.button(theme.t("users.reset_mfa"), key=f"reset_mfa_{member['id']}",
                     disabled=not confirm_mfa, width="stretch"):
            auth.reset_mfa(member["id"], ctx["user"]["email"], ctx["role"])
            st.success(theme.t("users.mfa_reset_ok"))
            st.rerun()

    theme.section(theme.t("users.workload"), theme.t("inv.assignee"))
    inv = services.investigations_df()
    rows = []
    for member in users:
        mine = inv[inv["assigned_to"] == member["email"]] if not inv.empty else inv
        rows.append({
            theme.t("users.select"): member["name"],
            theme.t("common.role"): _role_label(member["role"]),
            theme.t("users.workload_active"):
                int((mine["status"] != "CLOSED").sum()) if len(mine) else 0,
            theme.t("users.workload_confirmed"):
                int((mine["classification"] == "CONFIRMED_FRAUD").sum()) if len(mine) else 0,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    theme.section(theme.t("users.actions_title"))
    logs = db.query_df(
        "SELECT actor, action, target, ts FROM audit_logs WHERE action LIKE 'USER%' "
        "OR action LIKE 'ROLE%' OR action LIKE 'PASSWORD%' OR action LIKE 'MFA%' "
        "ORDER BY id DESC LIMIT 10"
    )
    if logs.empty:
        theme.empty(theme.t("users.no_action"))
    else:
        st.dataframe(logs, width="stretch", hide_index=True)
