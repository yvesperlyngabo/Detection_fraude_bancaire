"""Page Paramètres : profil, thème, notifications et politique de sécurité."""
from __future__ import annotations

import json

import streamlit as st

from core import auth, db, ml, services
from ui import theme


def render(ctx: dict) -> None:
    theme.page_header(
        "⚙", "Configuration", "Paramètres",
        "Préférences d'affichage, notifications et politique de gouvernance des modèles.",
    )
    tabs = st.tabs(["Profil & apparence", "Notifications", "Gouvernance ML", "Données & sécurité"])

    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            theme.section("Profil courant")
            st.markdown(f"**{ctx['user']['name']}**")
            st.caption(f"{ctx['user']['email']} · {auth.role_label(ctx['user']['role'])}")
            st.info(
                "L'application fonctionne sans authentification. Le rôle est un sélecteur de "
                "démonstration disponible dans la barre latérale."
            )
        with c2:
            theme.section("Apparence")
            mode = st.radio(
                "Thème", ["Sombre", "Clair"],
                index=0 if st.session_state.get("theme") == "dark" else 1,
                horizontal=True, key="theme_radio",
            )
            new_theme = "dark" if mode == "Sombre" else "light"
            if new_theme != st.session_state.get("theme"):
                st.session_state["theme"] = new_theme
                db.set_setting("theme", new_theme)
                st.rerun()
            st.caption("Le thème s'applique immédiatement à toute la plateforme.")
            density = st.select_slider("Densité d'affichage", ["Compacte", "Confortable", "Spacieuse"],
                                       value="Confortable")
            st.caption("Les tableaux restent défilables horizontalement sur mobile.")

    with tabs[1]:
        st.caption("Préférences enregistrées localement et appliquées aux notifications de la session.")
        c1, c2 = st.columns(2)
        with c1:
            critical = st.toggle(
                "M'alerter pour chaque alerte CRITICAL", value=db.get_setting("notify_critical", "1") == "1"
            )
            models = st.toggle(
                "M'alerter lors d'un changement de modèle", value=db.get_setting("notify_models", "1") == "1"
            )
        with c2:
            incidents = st.toggle(
                "M'alerter pour les incidents de sécurité", value=db.get_setting("notify_incidents", "1") == "1"
            )
            digest = st.toggle(
                "Résumé quotidien des fraudes", value=db.get_setting("notify_digest", "0") == "1"
            )
        if st.button("Enregistrer les préférences", type="primary", key="save_notif"):
            db.set_setting("notify_critical", int(critical))
            db.set_setting("notify_models", int(models))
            db.set_setting("notify_incidents", int(incidents))
            db.set_setting("notify_digest", int(digest))
            db.record_audit(ctx["user"]["email"], ctx["role"], "SETTINGS_UPDATED", "notifications",
                            {"critical": critical, "models": models, "incidents": incidents,
                             "digest": digest})
            st.success("Préférences enregistrées.")

    with tabs[2]:
        st.warning(
            "Politique : aucune activation automatique, aucun réentraînement automatique. "
            "Chaque activation requiert le statut VALIDATED, une empreinte conforme et une confirmation."
        )
        rows = []
        for channel in ml.CHANNELS:
            model = services.get_active_model(channel)
            bands = ml.score_bands(channel)
            rows.append({
                "Canal": ml.CHANNELS[channel]["label"],
                "Modèle actif": model["name"] if model else "—",
                "Seuil F1 (probabilité)": round(bands["p_f1"], 4),
                "Seuil F2 (probabilité)": round(bands["p_f2"], 4),
                "Score LOW max": bands["low_max"],
                "Score HIGH max": bands["high_max"],
            })
        st.dataframe(rows, width="stretch", hide_index=True)
        st.caption(
            "Les seuils sont issus des artefacts entraînés. Le score affiché est un rang percentile "
            "0-100, distinct de la probabilité interne utilisée pour appliquer ces seuils."
        )
        retention = st.number_input("Conservation des journaux d'audit (jours)", 30, 3650, 365, step=30,
                                    disabled=ctx["role"] != "admin")
        if ctx["role"] == "admin" and st.button("Enregistrer la politique", key="save_policy"):
            db.set_setting("audit_retention_days", int(retention))
            db.record_audit(ctx["user"]["email"], ctx["role"], "SETTINGS_UPDATED", "governance_ml",
                            {"audit_retention_days": int(retention)})
            st.success("Politique enregistrée.")

    with tabs[3]:
        st.markdown("**Principes appliqués**")
        st.markdown(
            "- Aucune donnée personnelle brute n'est stockée dans les transactions ou le journal.\n"
            "- Les identifiants de carte et noms sont remplacés par des identifiants techniques.\n"
            "- Le journal d'audit est une chaîne de hachés : toute altération est détectable.\n"
            "- Les secrets (mots de passe, jetons) sont exclus par filtrage.\n"
            "- Aucune suppression de log n'est exposée dans l'interface."
        )
        config = {
            "application": "FraudGuard AI",
            "version": "1.0.0",
            "theme": st.session_state.get("theme"),
            "roles": auth.ROLE_LABELS,
            "channels": {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS},
            "audit_retention_days": db.get_setting("audit_retention_days", "365"),
            "auto_retrain": False,
            "auto_activation": False,
        }
        st.download_button(
            "⬇️ Exporter la configuration (sans secret)",
            data=json.dumps(config, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="fraudguard_config.json", mime="application/json",
        )
        st.caption("Base locale : data/fraudguard.db (exclue du dépôt Git).")
