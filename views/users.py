"""Page Utilisateurs : équipe, rôles et périmètres d'accès (sans authentification)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import auth, db, services
from ui import theme


def render(ctx: dict) -> None:
    theme.page_header(
        "♟", "Séparation des responsabilités", "Utilisateurs",
        "Annuaire de l'équipe et périmètre d'accès aux modules. Aucun mot de passe n'est géré.",
    )
    st.caption(
        "L'application est volontairement sans authentification : le rôle courant se choisit dans la "
        "barre latérale. Cette page gère l'annuaire utilisé pour l'affectation des alertes et dossiers."
    )
    users = auth.list_users()
    df = pd.DataFrame(users)
    active = int(df["active"].sum())
    theme.stat_grid([
        {"label": "Membres", "value": len(df), "icon": "♟", "accent": theme.PRIMARY,
         "delta": "Annuaire de démonstration"},
        {"label": "Comptes actifs", "value": active, "icon": "✓",
         "accent": ml_color("LOW"), "delta": "Assignables"},
        {"label": "Administrateurs", "value": int((df["role"] == "admin").sum()), "icon": "🛡",
         "accent": ml_color("MEDIUM"), "delta": "Accès complet"},
        {"label": "Enquêteurs", "value": int((df["role"] == "investigator").sum()), "icon": "⌕",
         "accent": ml_color("HIGH"), "delta": "Investigations"},
    ])

    table = pd.DataFrame({
        "Nom": df["name"],
        "E-mail": df["email"],
        "Rôle": df["role"].map(auth.ROLE_LABELS),
        "Actif": df["active"].map({1: "Oui", 0: "Non"}),
        "Créé le": df["created_at"],
        "Dernière activité": df["last_login"].fillna("—"),
    })
    st.dataframe(table, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        theme.section("Ajouter un membre")
        with st.form("add_member"):
            name = st.text_input("Nom complet")
            email = st.text_input("E-mail professionnel")
            role = st.selectbox("Rôle", list(auth.ROLE_LABELS),
                                format_func=lambda r: auth.ROLE_LABELS[r])
            if st.form_submit_button("Ajouter", type="primary"):
                try:
                    auth.create_member(email, name, role, ctx["user"]["email"], ctx["role"])
                    st.success("Membre ajouté.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    with c2:
        theme.section("Modifier un membre")
        labels = [f"{u['name']} · {u['email']}" for u in users]
        selected = st.selectbox("Membre", labels, key="member_select")
        user = users[labels.index(selected)]
        with st.form("edit_member"):
            new_role = st.selectbox(
                "Rôle", list(auth.ROLE_LABELS), index=list(auth.ROLE_LABELS).index(user["role"]),
                format_func=lambda r: auth.ROLE_LABELS[r],
            )
            is_active = st.checkbox("Compte actif", value=bool(user["active"]))
            if st.form_submit_button("Enregistrer", type="primary"):
                admins = sum(1 for u in users if u["role"] == "admin" and u["active"])
                if user["role"] == "admin" and admins <= 1 and (new_role != "admin" or not is_active):
                    st.error("Impossible de désactiver le dernier administrateur.")
                else:
                    auth.update_member(
                        user["id"], {"role": new_role, "active": int(is_active)},
                        ctx["user"]["email"], ctx["role"],
                    )
                    st.success("Membre mis à jour.")
                    st.rerun()

    theme.section("Charge par enquêteur", "Dossiers actifs assignés")
    inv = services.investigations_df()
    rows = []
    for u in users:
        mine = inv[inv["assigned_to"] == u["email"]] if not inv.empty else inv
        rows.append({
            "Membre": u["name"], "Rôle": auth.role_label(u["role"]),
            "Dossiers actifs": int((mine["status"] != "CLOSED").sum()) if len(mine) else 0,
            "Fraudes confirmées": int((mine["classification"] == "CONFIRMED_FRAUD").sum()) if len(mine) else 0,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    theme.section("Dernières actions d'administration")
    logs = db.query_df(
        "SELECT actor, action, target, ts FROM audit_logs WHERE action LIKE 'USER%' "
        "OR action LIKE 'ROLE%' ORDER BY id DESC LIMIT 10"
    )
    if logs.empty:
        theme.empty("Aucune action enregistrée.")
    else:
        st.dataframe(logs, width="stretch", hide_index=True)


def ml_color(level: str) -> str:
    from core import ml
    return ml.RISK_COLORS[level]
