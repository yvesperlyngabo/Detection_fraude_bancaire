"""Page Alertes : file de traitement priorisée et actions analyste."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, ml, services
from ui import details, theme

PRIORITY_ICONS = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🔵", "LOW": "🟢"}


def _table(alerts: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Alerte": alerts["code"],
        "Transaction": alerts["external_id"],
        "Canal": alerts["channel"].map({c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        "Montant": alerts["amount"].map(lambda v: f"{v:,.0f} $"),
        "Score": alerts["score"].round(0).astype(int),
        "Priorité": alerts["priority"].map(lambda v: f"{PRIORITY_ICONS.get(v,'')} {v}"),
        "Statut": alerts["status"],
        "Assignée à": alerts["assigned_to"].fillna("—"),
        "Créée le": alerts["created_at"],
    })


def _detail(alert: dict, ctx: dict) -> None:
    theme.section("Fiche alerte", alert["code"])
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(theme.risk_badge(alert["priority"]), unsafe_allow_html=True)
    c2.markdown(theme.badge(alert["status"], alert["status"].lower()), unsafe_allow_html=True)
    c3.metric("Score", f"{alert['score']:.0f}/100")
    c4.metric("Décision modèle", alert["decision"])

    st.caption(
        f"{alert['external_id']} · {ml.CHANNELS[alert['channel']]['label']} · "
        f"{alert['amount']:,.2f} $ · {alert['occurred_at']} · réf. {alert['explanation_ref']}"
    )

    members = auth.users_by_role("analyst", "investigator", "admin")
    labels = [f"{u['name']} ({auth.role_label(u['role'])})" for u in members]
    emails = [u["email"] for u in members]
    current = alert["assigned_to"] or "—"
    with st.form(f"alert_actions_{alert['id']}"):
        c1, c2 = st.columns(2)
        assign_idx = emails.index(current) if current in emails else 0
        chosen = c1.selectbox("Attribuer / réattribuer à", labels, index=assign_idx)
        statuses = services.ALERT_STATUSES
        status_idx = statuses.index(alert["status"]) if alert["status"] in statuses else 0
        new_status = c2.selectbox("Nouveau statut", statuses, index=status_idx)
        note = st.text_area("Note de traitement", placeholder="Contexte, vérifications effectuées…")
        confirm = st.checkbox(
            "Je confirme cette action (obligatoire pour clôturer une alerte)",
            key=f"confirm_alert_{alert['id']}",
        )
        submitted = st.form_submit_button("Appliquer", type="primary")
    if submitted:
        if new_status == "CLOSED" and not confirm:
            st.error("La clôture d'une alerte exige une confirmation explicite.")
        else:
            services.update_alert(
                alert["id"], ctx["user"]["email"], ctx["role"],
                status=new_status, assigned_to=emails[labels.index(chosen)], note=note,
            )
            db_notify = f"Alerte {alert['code']} mise à jour : {new_status}."
            st.success(db_notify)
            st.rerun()

    c1, c2 = st.columns([1, 2])
    with c1:
        if st.button("Ouvrir une investigation", type="primary", key=f"inv_{alert['id']}"):
            inv_id = services.create_investigation(alert["id"], ctx["user"]["email"], ctx["role"])
            st.success(f"Dossier d'investigation créé : {services.get_investigation(inv_id)['code']}")
            st.rerun()
    with c2:
        st.caption("Distinction : la recommandation BLOCK du modèle n'est pas une fraude confirmée. "
                   "Seule une investigation clôturée avec CONFIRMED_FRAUD fait foi.")

    theme.section("Historique de l'alerte")
    theme.timeline(services.alert_events(alert["id"]))

    tx = services.get_transaction(alert["transaction_id"])
    if tx:
        theme.section("Transaction concernée")
        details.transaction_panel(tx)


def render(ctx: dict) -> None:
    theme.page_header(
        "△", "File de traitement", "Alertes",
        "Alertes générées par le moteur, classées par priorité et assignables aux analystes.",
    )
    df = services.alerts_df(period_days=ctx["period"], search=ctx.get("search", ""))
    counts = df["priority"].value_counts()
    theme.stat_grid([
        {"label": "Alertes critiques", "value": int(counts.get("CRITICAL", 0)), "icon": "🔴",
         "accent": ml.RISK_COLORS["CRITICAL"], "delta": "Traitement immédiat requis"},
        {"label": "Alertes élevées", "value": int(counts.get("HIGH", 0)), "icon": "🟠",
         "accent": ml.RISK_COLORS["HIGH"], "delta": "À traiter sous 24 h"},
        {"label": "En investigation", "value": int((df["status"] == "INVESTIGATING").sum()),
         "icon": "⌕", "accent": theme.PRIMARY, "delta": "Dossiers ouverts"},
        {"label": "Clôturées", "value": int((df["status"] == "CLOSED").sum()),
         "icon": "✓", "accent": ml.RISK_COLORS["LOW"], "delta": "Sur la période"},
    ])

    with st.expander("Filtres", expanded=True):
        c1, c2, c3 = st.columns(3)
        status = c1.multiselect("Statut", services.ALERT_STATUSES, default=services.ALERT_STATUSES)
        priority = c2.multiselect("Priorité", services.PRIORITY_ORDER, default=services.PRIORITY_ORDER)
        channel = c3.selectbox(
            "Canal", ["Tous"] + list(ml.CHANNELS),
            format_func=lambda c: "Tous" if c == "Tous" else ml.CHANNELS[c]["label"],
        )
    filtered = services.alerts_df(
        status=status or None, priority=priority or None, channel=channel,
        period_days=ctx["period"], search=ctx.get("search", ""),
    )

    if filtered.empty:
        theme.empty("Aucune alerte ne correspond aux filtres.")
        return
    event = st.dataframe(
        _table(filtered), width="stretch", hide_index=True, height=420,
        on_select="rerun", selection_mode="single-row", key="alerts_table",
    )
    st.caption("Sélectionnez une alerte pour ouvrir sa fiche, l'assigner et suivre son historique.")
    try:
        rows = event["selection"]["rows"]
    except Exception:
        rows = []
    if rows:
        alert = services.get_alert(filtered.iloc[rows[0]]["id"])
        if alert:
            _detail(alert, ctx)
