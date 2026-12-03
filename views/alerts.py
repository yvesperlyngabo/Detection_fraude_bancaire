"""Page Alertes : file priorisée, pagination serveur, exports et traitement analyste."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, ml, services
from ui import components, details, theme

PRIORITY_ICONS = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🔵", "LOW": "🟢"}
SORT_LABELS = {
    "created_at": "common.date",
    "priority": "alerts.priority",
    "status": "common.status",
    "code": "alerts.alert",
    "amount": "common.amount",
    "score": "common.score",
}


def _display(alerts: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        theme.t("alerts.alert"): alerts["code"],
        theme.t("alerts.transaction"): alerts["external_id"],
        theme.t("common.channel"): alerts["channel"].map(
            {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        theme.t("common.amount"): alerts["amount"].map(lambda v: f"{v:,.0f} $"),
        theme.t("common.score"): alerts["score"].round(0).astype(int),
        theme.t("alerts.priority"): alerts["priority"].map(
            lambda v: f"{PRIORITY_ICONS.get(v, '')} {v}"),
        theme.t("common.status"): alerts["status"].map(theme.status_label),
        theme.t("alerts.assigned"): alerts["assigned_to"].fillna("—"),
        theme.t("alerts.created"): alerts["created_at"],
    })


def _export_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "alert_code": df["code"],
        "transaction_id": df["external_id"],
        "channel": df["channel"].map({c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        "amount_usd": df["amount"].round(2),
        "risk_score": df["score"].round(1),
        "priority": df["priority"],
        "status": df["status"],
        "assigned_to": df["assigned_to"],
        "title": df["title"],
        "created_at": df["created_at"],
    })


def _assignable(ctx: dict) -> tuple[list[str], list[str]]:
    members = auth.users_by_role("analyst", "investigator", "admin")
    if not members:
        members = [ctx["user"]]
    labels = [f"{u['name']} ({auth.role_label(u['role'], theme.lang())})" for u in members]
    return labels, [u["email"] for u in members]


def _detail(alert: dict, ctx: dict) -> None:
    theme.section(theme.t("alerts.detail"), alert["code"])
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(theme.risk_badge(alert["priority"]), unsafe_allow_html=True)
    c2.markdown(theme.badge(theme.status_label(alert["status"]), alert["status"].lower()),
                unsafe_allow_html=True)
    c3.metric(theme.t("common.score"), f"{alert['score']:.0f}/100")
    c4.metric(theme.t("common.decision"), alert["decision"])

    st.caption(
        f"{alert['external_id']} · {ml.CHANNELS[alert['channel']]['label']} · "
        f"{alert['amount']:,.2f} $ · {alert['occurred_at']} · "
        f"{alert['explanation_ref']}"
    )

    can_manage = auth.has_perm(ctx["user"], "alerts.manage")
    labels, emails = _assignable(ctx)
    current = alert["assigned_to"] or "—"
    with st.form(f"alert_actions_{alert['id']}"):
        c1, c2 = st.columns(2)
        assign_idx = emails.index(current) if current in emails else 0
        chosen = c1.selectbox(theme.t("alerts.assign"), labels, index=assign_idx,
                              disabled=not can_manage)
        statuses = services.ALERT_STATUSES
        status_idx = statuses.index(alert["status"]) if alert["status"] in statuses else 0
        new_status = c2.selectbox(
            theme.t("alerts.new_status"), statuses, index=status_idx,
            format_func=theme.status_label, disabled=not can_manage,
        )
        note = st.text_area(theme.t("alerts.note"), disabled=not can_manage,
                            placeholder=theme.t("alerts.note"))
        confirm = st.checkbox(theme.t("alerts.confirm_close"),
                              key=f"confirm_alert_{alert['id']}", disabled=not can_manage)
        submitted = st.form_submit_button(theme.t("alerts.apply"), type="primary",
                                          disabled=not can_manage)
    if submitted:
        if new_status == "CLOSED" and not confirm:
            st.error(theme.t("alerts.confirm_close"))
        else:
            services.update_alert(
                alert["id"], ctx["user"]["email"], ctx["role"],
                status=new_status, assigned_to=emails[labels.index(chosen)], note=note,
            )
            st.success(theme.t("alerts.updated"))
            st.rerun()

    c1, c2 = st.columns([1, 2])
    with c1:
        if auth.has_perm(ctx["user"], "alerts.manage") and st.button(
                theme.t("alerts.open_investigation"), type="primary",
                key=f"inv_{alert['id']}"):
            inv_id = services.create_investigation(
                alert["id"], ctx["user"]["email"], ctx["role"])
            code = services.get_investigation(inv_id)["code"]
            st.success(theme.t("alerts.investigation_created", code=code))
            st.rerun()
    with c2:
        st.caption(
            "La recommandation BLOCK du modèle n'est pas une fraude confirmée. "
            "Seule une investigation clôturée avec CONFIRMED_FRAUD fait foi."
        )

    theme.section(theme.t("alerts.history"))
    theme.timeline(services.alert_events(alert["id"]))

    tx = services.get_transaction(alert["transaction_id"])
    if tx:
        theme.section(theme.t("alerts.transaction"))
        details.transaction_panel(tx)


def render(ctx: dict) -> None:
    components.apply_pending_filters("al")
    theme.page_header(
        "△", theme.t("alerts.eyebrow"), theme.t("page.alerts.title"),
        theme.t("page.alerts.subtitle"),
    )

    st.session_state.setdefault("al_status", list(services.ALERT_STATUSES))
    st.session_state.setdefault("al_priority", list(services.PRIORITY_ORDER))
    st.session_state.setdefault("al_channel", "Tous")
    st.session_state.setdefault("al_sort", "created_at")
    st.session_state.setdefault("al_order", "desc")

    with st.expander("🔎 " + theme.t("common.filters"), expanded=False):
        c1, c2, c3 = st.columns(3)
        status = c1.multiselect(
            theme.t("common.status"), services.ALERT_STATUSES,
            format_func=theme.status_label, key="al_status",
        )
        priority = c2.multiselect(
            theme.t("alerts.priority"), services.PRIORITY_ORDER, key="al_priority",
        )
        channel = c3.selectbox(
            theme.t("common.channel"), ["Tous"] + list(ml.CHANNELS),
            format_func=lambda c: theme.t("common.all") if c == "Tous"
            else ml.CHANNELS[c]["label"],
            key="al_channel",
        )
        c4, c5 = st.columns([2, 1])
        sort = c4.selectbox(
            theme.t("common.sort_by"), list(SORT_LABELS),
            format_func=lambda key: theme.t(SORT_LABELS[key]), key="al_sort",
        )
        order = c5.radio(
            theme.t("common.order"), ["desc", "asc"],
            format_func=lambda value: theme.t("common.sort_desc" if value == "desc"
                                              else "common.sort_asc"),
            horizontal=True, key="al_order",
        )

    filters = {
        "al_status": list(status), "al_priority": list(priority),
        "al_channel": channel, "al_sort": sort, "al_order": order,
    }
    common = dict(
        status=status or None, priority=priority or None, channel=channel,
        period_days=ctx["period"], search=ctx.get("search", ""),
    )
    summary = services.alerts_summary(**common)
    total = summary["count"]

    theme.stat_grid([
        {"label": theme.t("alerts.priority") + " CRITICAL", "value": summary["critical"],
         "icon": "🔴", "accent": ml.RISK_COLORS["CRITICAL"], "delta": theme.t("common.status")},
        {"label": theme.t("alerts.priority") + " HIGH", "value": summary["high"],
         "icon": "🟠", "accent": ml.RISK_COLORS["HIGH"], "delta": theme.t("common.status")},
        {"label": theme.status_label("INVESTIGATING"), "value": summary["investigating"],
         "icon": "⌕", "accent": theme.PRIMARY, "delta": theme.t("nav.investigations")},
        {"label": theme.status_label("CLOSED"), "value": summary["closed"],
         "icon": "✓", "accent": ml.RISK_COLORS["LOW"], "delta": theme.t("common.total")},
    ])

    components.saved_views("al", "alerts", filters, ctx["user"], ctx["role"])

    scope = (
        f"status={','.join(status) or 'none'}; priority={','.join(priority) or 'none'}; "
        f"channel={channel}; period={ctx['period']}d; sort={sort} {order}"
    )
    page, page_size = components.page_state("al", total)
    df, total = services.alerts_page(
        page=page, page_size=page_size, sort=sort, order=order, **common,
    )

    c1, c2 = st.columns([1, 4], vertical_alignment="bottom")
    with c1:
        if auth.has_perm(ctx["user"], "alerts.export"):
            export_df = _export_frame(services.alerts_export_df(
                sort=sort, order=order, **common))
            components.export_controls(
                export_df, theme.t("page.alerts.title"), "alerts", "al_export",
                ctx["user"], ctx["role"], scope,
            )
    with c2:
        components.pagination("al", total)

    if df.empty:
        theme.empty(theme.t("alerts.empty"))
        return

    event = st.dataframe(
        _display(df), width="stretch", hide_index=True, height=420,
        on_select="rerun", selection_mode="single-row", key="alerts_table",
    )
    st.caption(theme.t("alerts.detail"))
    try:
        rows = event["selection"]["rows"]
    except Exception:
        rows = []
    if rows:
        alert = services.get_alert(df.iloc[rows[0]]["id"])
        if alert:
            _detail(alert, ctx)
