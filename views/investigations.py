"""Page Investigations : dossiers, affectation, notes et classification finale."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, ml, services
from ui import details, theme


def _table(inv: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Dossier": inv["code"],
        "Transaction": inv["external_id"],
        "Canal": inv["channel"].map({c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        "Montant": inv["amount"].map(lambda v: f"{v:,.0f} $"),
        "Score": inv["score"].round(0).astype(int),
        "Statut": inv["status"],
        "Classification": inv["classification"],
        "Assigné à": inv["assigned_to"].fillna("—"),
        "Mise à jour": inv["updated_at"],
    })


def _detail(inv: dict, ctx: dict) -> None:
    theme.section("Dossier d'investigation", inv["code"])
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(theme.badge(inv["classification"], inv["classification"].lower()), unsafe_allow_html=True)
    c2.markdown(theme.badge(inv["status"], inv["status"].lower()), unsafe_allow_html=True)
    c3.metric("Score", f"{inv['score']:.0f}/100")
    c4.metric("Alerte liée", inv["alert_code"] or "—")

    st.caption(
        f"{inv['external_id']} · {ml.CHANNELS[inv['channel']]['label']} · "
        f"{inv['amount']:,.2f} $ · décision modèle {inv['decision']}"
    )
    if inv["conclusion"]:
        st.info(f"Conclusion : {inv['conclusion']}")

    members = auth.users_by_role("investigator", "analyst", "admin")
    labels = [f"{u['name']} ({auth.role_label(u['role'])})" for u in members]
    emails = [u["email"] for u in members]
    current = inv["assigned_to"] or "—"

    with st.form(f"inv_form_{inv['id']}"):
        c1, c2 = st.columns(2)
        idx = emails.index(current) if current in emails else 0
        chosen = c1.selectbox("Enquêteur assigné", labels, index=idx)
        status_idx = services.INVESTIGATION_STATUSES.index(inv["status"]) \
            if inv["status"] in services.INVESTIGATION_STATUSES else 0
        status = c2.selectbox("Statut", services.INVESTIGATION_STATUSES, index=status_idx)
        class_idx = services.CLASSIFICATIONS.index(inv["classification"]) \
            if inv["classification"] in services.CLASSIFICATIONS else 0
        classification = st.selectbox("Classification finale", services.CLASSIFICATIONS, index=class_idx,
                                      help="PENDING tant que l'enquête n'est pas conclue.")
        conclusion = st.text_area("Conclusion", value=inv["conclusion"] or "",
                                  placeholder="Faits établis, pièces consultées, décision…")
        confirm = st.checkbox(
            "Je confirme la classification finale (action irréversible dans l'interface)",
            key=f"inv_confirm_{inv['id']}",
        )
        submitted = st.form_submit_button("Enregistrer", type="primary")
    if submitted:
        if classification != "PENDING" and not confirm:
            st.error("La classification finale exige une confirmation explicite.")
        else:
            services.update_investigation(
                inv["id"], ctx["user"]["email"], ctx["role"],
                assigned_to=emails[labels.index(chosen)], status=status,
                classification=classification, conclusion=conclusion,
            )
            st.success("Dossier mis à jour.")
            st.rerun()

    theme.section("Notes d'enquête")
    with st.form(f"note_form_{inv['id']}"):
        note = st.text_area("Ajouter une note", placeholder="Observation, pièce jointe, échange client…")
        if st.form_submit_button("Ajouter la note"):
            try:
                services.add_investigation_note(inv["id"], ctx["user"]["email"], note)
                st.success("Note ajoutée.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    notes = services.investigation_notes(inv["id"])
    if notes.empty:
        theme.empty("Aucune note pour ce dossier.")
    else:
        for _, n in notes.iterrows():
            st.markdown(f"""
            <div class="fg-list-item">
              <div class="l"><span class="t">{n['actor']}</span><span class="s">{n['note']}</span></div>
              <span class="s">{n['created_at']}</span>
            </div>""", unsafe_allow_html=True)

    theme.section("Historique complet")
    if inv["alert_id"]:
        theme.timeline(services.alert_events(inv["alert_id"]))
    tx = services.get_transaction(inv["transaction_id"])
    if tx:
        theme.section("Transaction concernée")
        details.transaction_panel(tx)


def render(ctx: dict) -> None:
    theme.page_header(
        "⌕", "Enquêtes", "Investigations",
        "Suivi des dossiers, affectation des enquêteurs et classification finale.",
    )
    df = services.investigations_df(search=ctx.get("search", ""))
    confirmed = int((df["classification"] == "CONFIRMED_FRAUD").sum()) if not df.empty else 0
    pending = int((df["classification"] == "PENDING").sum()) if not df.empty else 0
    closed = int((df["status"] == "CLOSED").sum()) if not df.empty else 0
    theme.stat_grid([
        {"label": "Dossiers ouverts", "value": int((df["status"] != "CLOSED").sum()) if not df.empty else 0,
         "icon": "⌕", "accent": theme.PRIMARY, "delta": "Suivi en cours"},
        {"label": "Fraudes confirmées", "value": confirmed, "icon": "🔴",
         "accent": ml.RISK_COLORS["CRITICAL"], "delta": "Après enquête"},
        {"label": "En attente de décision", "value": pending, "icon": "◷",
         "accent": ml.RISK_COLORS["HIGH"], "delta": "Classification PENDING"},
        {"label": "Dossiers clôturés", "value": closed, "icon": "✓",
         "accent": ml.RISK_COLORS["LOW"], "delta": "Sur la période"},
    ])

    c1, c2, c3 = st.columns(3)
    status = c1.multiselect("Statut", services.INVESTIGATION_STATUSES, default=services.INVESTIGATION_STATUSES)
    classification = c2.multiselect("Classification", services.CLASSIFICATIONS, default=services.CLASSIFICATIONS)
    members = auth.users_by_role("investigator", "analyst", "admin")
    assignee = c3.selectbox("Assigné à", ["Tous"] + [u["email"] for u in members])

    filtered = services.investigations_df(
        status=status or None, classification=classification or None,
        assigned_to=None if assignee == "Tous" else assignee,
        search=ctx.get("search", ""),
    )
    if filtered.empty:
        theme.empty("Aucune investigation ne correspond aux filtres.")
        return

    event = st.dataframe(
        _table(filtered), width="stretch", hide_index=True, height=400,
        on_select="rerun", selection_mode="single-row", key="inv_table",
    )
    st.caption("Sélectionnez un dossier pour consulter l'historique et enregistrer une conclusion.")
    try:
        rows = event["selection"]["rows"]
    except Exception:
        rows = []
    if rows:
        inv = services.get_investigation(filtered.iloc[rows[0]]["id"])
        if inv:
            _detail(inv, ctx)
