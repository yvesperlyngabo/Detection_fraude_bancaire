"""Page Investigations : dossiers paginés, filtres, exports et classification finale."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, ml, services
from ui import components, details, theme

SORT_LABELS = {
    "updated_at": "inv.updated",
    "status": "common.status",
    "classification": "inv.classification",
    "code": "inv.case",
    "amount": "common.amount",
    "score": "common.score",
}


def _display(inv: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        theme.t("inv.case"): inv["code"],
        theme.t("alerts.transaction"): inv["external_id"],
        theme.t("common.channel"): inv["channel"].map(
            {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        theme.t("common.amount"): inv["amount"].map(lambda v: f"{v:,.0f} $"),
        theme.t("common.score"): inv["score"].round(0).astype(int),
        theme.t("common.status"): inv["status"].map(theme.status_label),
        theme.t("inv.classification"): inv["classification"].map(theme.status_label),
        theme.t("inv.assignee"): inv["assigned_to"].fillna("—"),
        theme.t("inv.updated"): inv["updated_at"],
    })


def _export_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "case_code": df["code"],
        "alert_code": df["alert_id"],
        "transaction_id": df["external_id"],
        "channel": df["channel"].map({c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        "amount_usd": df["amount"].round(2),
        "risk_score": df["score"].round(1),
        "status": df["status"],
        "classification": df["classification"],
        "assigned_to": df["assigned_to"],
        "conclusion": df["conclusion"],
        "updated_at": df["updated_at"],
    })


def _assignable(ctx: dict) -> tuple[list[str], list[str]]:
    members = auth.users_by_role("investigator", "analyst", "admin")
    if not members:
        members = [ctx["user"]]
    labels = [f"{u['name']} ({auth.role_label(u['role'], theme.lang())})" for u in members]
    return labels, [u["email"] for u in members]


def _detail(inv: dict, ctx: dict) -> None:
    theme.section(theme.t("inv.detail"), inv["code"])
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(theme.badge(theme.status_label(inv["classification"]),
                            inv["classification"].lower()), unsafe_allow_html=True)
    c2.markdown(theme.badge(theme.status_label(inv["status"]), inv["status"].lower()),
                unsafe_allow_html=True)
    c3.metric(theme.t("common.score"), f"{inv['score']:.0f}/100")
    c4.metric(theme.t("alerts.alert"), inv["alert_code"] or "—")

    st.caption(
        f"{inv['external_id']} · {ml.CHANNELS[inv['channel']]['label']} · "
        f"{inv['amount']:,.2f} $ · {theme.t('common.decision')} {inv['decision']}"
    )
    if inv["conclusion"]:
        st.info(f"{theme.t('inv.conclusion')} : {inv['conclusion']}")

    can_manage = auth.has_perm(ctx["user"], "investigations.manage")
    labels, emails = _assignable(ctx)
    current = inv["assigned_to"] or "—"

    with st.form(f"inv_form_{inv['id']}"):
        c1, c2 = st.columns(2)
        idx = emails.index(current) if current in emails else 0
        chosen = c1.selectbox(theme.t("inv.investigator"), labels, index=idx,
                              disabled=not can_manage)
        status_idx = services.INVESTIGATION_STATUSES.index(inv["status"]) \
            if inv["status"] in services.INVESTIGATION_STATUSES else 0
        status = c2.selectbox(
            theme.t("common.status"), services.INVESTIGATION_STATUSES, index=status_idx,
            format_func=theme.status_label, disabled=not can_manage,
        )
        class_idx = services.CLASSIFICATIONS.index(inv["classification"]) \
            if inv["classification"] in services.CLASSIFICATIONS else 0
        classification = st.selectbox(
            theme.t("inv.final_classification"), services.CLASSIFICATIONS, index=class_idx,
            format_func=theme.status_label, disabled=not can_manage,
            help=theme.t("status.pending"),
        )
        conclusion = st.text_area(
            theme.t("inv.conclusion"), value=inv["conclusion"] or "",
            placeholder=theme.t("inv.conclusion"), disabled=not can_manage,
        )
        confirm = st.checkbox(theme.t("inv.confirm_classification"),
                              key=f"inv_confirm_{inv['id']}", disabled=not can_manage)
        submitted = st.form_submit_button(theme.t("common.save"), type="primary",
                                          disabled=not can_manage)
    if submitted:
        if classification != "PENDING" and not confirm:
            st.error(theme.t("inv.confirm_classification"))
        else:
            services.update_investigation(
                inv["id"], ctx["user"]["email"], ctx["role"],
                assigned_to=emails[labels.index(chosen)], status=status,
                classification=classification, conclusion=conclusion,
            )
            st.success(theme.t("inv.saved"))
            st.rerun()

    theme.section(theme.t("inv.notes"))
    with st.form(f"note_form_{inv['id']}"):
        note = st.text_area(theme.t("inv.add_note"), placeholder=theme.t("inv.add_note"),
                            disabled=not can_manage)
        if st.form_submit_button(theme.t("inv.add_note"), disabled=not can_manage):
            try:
                services.add_investigation_note(inv["id"], ctx["user"]["email"], note)
                st.success(theme.t("inv.note_added"))
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    notes = services.investigation_notes(inv["id"])
    if notes.empty:
        theme.empty(theme.t("inv.no_note"))
    else:
        for _, n in notes.iterrows():
            st.markdown(f"""
            <div class="fg-list-item">
              <div class="l"><span class="t">{n['actor']}</span><span class="s">{n['note']}</span></div>
              <span class="s">{n['created_at']}</span>
            </div>""", unsafe_allow_html=True)

    theme.section(theme.t("inv.history"))
    if inv["alert_id"]:
        theme.timeline(services.alert_events(inv["alert_id"]))
    tx = services.get_transaction(inv["transaction_id"])
    if tx:
        theme.section(theme.t("alerts.transaction"))
        details.transaction_panel(tx)


def render(ctx: dict) -> None:
    components.apply_pending_filters("iv")
    theme.page_header(
        "⌕", theme.t("inv.eyebrow"), theme.t("page.investigations.title"),
        theme.t("page.investigations.subtitle"),
    )

    members = auth.users_by_role("investigator", "analyst", "admin")
    assignees = ["Tous"] + [u["email"] for u in members]
    st.session_state.setdefault("iv_status", list(services.INVESTIGATION_STATUSES))
    st.session_state.setdefault("iv_classification", list(services.CLASSIFICATIONS))
    st.session_state.setdefault("iv_assignee", "Tous")
    st.session_state.setdefault("iv_sort", "updated_at")
    st.session_state.setdefault("iv_order", "desc")

    with st.expander("🔎 " + theme.t("common.filters"), expanded=False):
        c1, c2, c3 = st.columns(3)
        status = c1.multiselect(
            theme.t("common.status"), services.INVESTIGATION_STATUSES,
            format_func=theme.status_label, key="iv_status",
        )
        classification = c2.multiselect(
            theme.t("inv.classification"), services.CLASSIFICATIONS,
            format_func=theme.status_label, key="iv_classification",
        )
        assignee = c3.selectbox(
            theme.t("inv.assignee"), assignees,
            format_func=lambda value: theme.t("common.all") if value == "Tous" else value,
            key="iv_assignee",
        )
        c4, c5 = st.columns([2, 1])
        sort = c4.selectbox(
            theme.t("common.sort_by"), list(SORT_LABELS),
            format_func=lambda key: theme.t(SORT_LABELS[key]), key="iv_sort",
        )
        order = c5.radio(
            theme.t("common.order"), ["desc", "asc"],
            format_func=lambda value: theme.t("common.sort_desc" if value == "desc"
                                              else "common.sort_asc"),
            horizontal=True, key="iv_order",
        )

    filters = {
        "iv_status": list(status), "iv_classification": list(classification),
        "iv_assignee": assignee, "iv_sort": sort, "iv_order": order,
    }
    common = dict(
        status=status or None, classification=classification or None,
        assigned_to=None if assignee == "Tous" else assignee,
        search=ctx.get("search", ""),
    )
    summary = services.investigations_summary(**common)
    total = summary["n"]

    theme.stat_grid([
        {"label": theme.status_label("OPEN") + " / " + theme.status_label("IN_PROGRESS"),
         "value": summary["open"], "icon": "⌕", "accent": theme.PRIMARY,
         "delta": theme.t("nav.investigations")},
        {"label": theme.status_label("CONFIRMED_FRAUD"), "value": summary["confirmed"],
         "icon": "🔴", "accent": ml.RISK_COLORS["CRITICAL"], "delta": theme.t("common.status")},
        {"label": theme.status_label("PENDING"), "value": summary["pending"],
         "icon": "◷", "accent": ml.RISK_COLORS["HIGH"], "delta": theme.t("inv.classification")},
        {"label": theme.status_label("CLOSED"), "value": summary["closed"],
         "icon": "✓", "accent": ml.RISK_COLORS["LOW"], "delta": theme.t("common.total")},
    ])

    components.saved_views("iv", "investigations", filters, ctx["user"], ctx["role"])

    scope = (
        f"status={','.join(status) or 'none'}; "
        f"classification={','.join(classification) or 'none'}; "
        f"assignee={assignee}; sort={sort} {order}"
    )
    page, page_size = components.page_state("iv", total)
    df, total = services.investigations_page(
        page=page, page_size=page_size, sort=sort, order=order, **common,
    )

    c1, c2 = st.columns([1, 4], vertical_alignment="bottom")
    with c1:
        if auth.has_perm(ctx["user"], "investigations.export"):
            export_df = _export_frame(services.investigations_export_df(
                sort=sort, order=order, **common))
            components.export_controls(
                export_df, theme.t("page.investigations.title"), "investigations",
                "iv_export", ctx["user"], ctx["role"], scope,
            )
    with c2:
        components.pagination("iv", total)

    if df.empty:
        theme.empty(theme.t("inv.empty"))
        return

    event = st.dataframe(
        _display(df), width="stretch", hide_index=True, height=400,
        on_select="rerun", selection_mode="single-row", key="inv_table",
    )
    st.caption(theme.t("inv.detail"))
    try:
        rows = event["selection"]["rows"]
    except Exception:
        rows = []
    if rows:
        inv = services.get_investigation(df.iloc[rows[0]]["id"])
        if inv:
            _detail(inv, ctx)
