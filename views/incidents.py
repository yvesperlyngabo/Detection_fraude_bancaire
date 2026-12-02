"""Page Incidents : gestion des incidents de sécurité."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, db, ml, services
from ui import theme


def render(ctx: dict) -> None:
    theme.page_header(
        "⚠", "Sécurité opérationnelle", "Incidents",
        "Suivi des incidents de sécurité et de disponibilité affectant la plateforme.",
    )
    df = services.incidents_df()
    open_count = int((df["status"] != "CLOSED").sum()) if not df.empty else 0
    critical = int(((df["severity"] == "CRITICAL") & (df["status"] != "CLOSED")).sum()) if not df.empty else 0
    mitigated = int((df["status"] == "MITIGATED").sum()) if not df.empty else 0
    theme.stat_grid([
        {"label": "Incidents ouverts", "value": open_count, "icon": "⚠",
         "accent": ml.RISK_COLORS["HIGH"], "delta": "Suivi actif"},
        {"label": "Critiques non résolus", "value": critical, "icon": "🔴",
         "accent": ml.RISK_COLORS["CRITICAL"], "delta": "Escalade immédiate"},
        {"label": "Atténués", "value": mitigated, "icon": "🛡",
         "accent": ml.RISK_COLORS["MEDIUM"], "delta": "En attente de clôture"},
        {"label": "Clôturés", "value": int((df["status"] == "CLOSED").sum()) if not df.empty else 0,
         "icon": "✓", "accent": ml.RISK_COLORS["LOW"], "delta": "Historique conservé"},
    ])

    if ctx["role"] in ("admin", "analyst") and st.button("Déclarer un incident", key="new_incident"):
        st.session_state["show_incident_form"] = not st.session_state.get("show_incident_form", False)
    if ctx["role"] in ("admin", "analyst") and st.session_state.get("show_incident_form"):
        with st.form("incident_form"):
            c1, c2, c3 = st.columns([2, 1, 2])
            title = c1.text_input("Titre")
            severity = c2.selectbox("Sévérité", ml.RISK_ORDER[::-1])
            owner = c3.selectbox("Responsable", [u["email"] for u in auth.list_users(active_only=True)])
            description = st.text_area("Description")
            if st.form_submit_button("Créer l'incident", type="primary"):
                try:
                    services.create_incident(title, severity, description, owner,
                                             ctx["user"]["email"], ctx["role"])
                    st.session_state["show_incident_form"] = False
                    st.success("Incident déclaré.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    if df.empty:
        theme.empty("Aucun incident enregistré.")
        return

    labels = [f"{r['code']} · {r['title']}" for _, r in df.iterrows()]
    selected = st.selectbox("Sélectionner un incident", labels, key="incident_select")
    incident = df.iloc[labels.index(selected)].to_dict()

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(theme.risk_badge(incident["severity"]), unsafe_allow_html=True)
    c2.markdown(theme.badge(incident["status"], incident["status"].lower()), unsafe_allow_html=True)
    c3.metric("Responsable", incident["owner"].split("@")[0])
    c4.metric("Créé le", incident["created_at"][:10])

    st.markdown(f"**{incident['code']} — {incident['title']}**")
    st.info(incident["description"] or "Pas de description.")
    st.caption(f"Dernière mise à jour : {incident['updated_at']} · résolu le : {incident['resolved_at'] or '—'}")

    if ctx["role"] in ("admin", "analyst", "investigator"):
        with st.form(f"incident_status_{incident['id']}"):
            idx = services.INCIDENT_STATUSES.index(incident["status"])
            status = st.selectbox("Nouveau statut", services.INCIDENT_STATUSES, index=idx)
            note = st.text_area("Note de suivi")
            confirm = st.checkbox("Je confirme la clôture de cet incident",
                                  key=f"incident_confirm_{incident['id']}")
            if st.form_submit_button("Mettre à jour", type="primary"):
                if status == "CLOSED" and not confirm:
                    st.error("La clôture exige une confirmation explicite.")
                else:
                    services.update_incident(incident["id"], status,
                                             ctx["user"]["email"], ctx["role"], note)
                    st.success("Incident mis à jour.")
                    st.rerun()

    theme.section("Historique lié à cet incident")
    logs = db.query_df(
        "SELECT ts, actor, action, details FROM audit_logs WHERE target = ? OR target = ? "
        "ORDER BY id DESC LIMIT 15",
        (incident["id"], incident["code"]),
    )
    if logs.empty:
        theme.empty("Aucune entrée d'audit liée.")
    else:
        st.dataframe(logs, width="stretch", hide_index=True)

    theme.section("Tous les incidents")
    st.dataframe(
        pd.DataFrame({
            "Code": df["code"], "Titre": df["title"], "Sévérité": df["severity"],
            "Statut": df["status"], "Responsable": df["owner"],
            "Créé le": df["created_at"], "Résolu le": df["resolved_at"].fillna("—"),
        }),
        width="stretch", hide_index=True,
    )
