"""Page Modèles ML : registre, performances et activation contrôlée."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core import ml, services
from ui import theme


def _card(model: dict) -> None:
    status = model["status"]
    accent = ml.RISK_COLORS["LOW"] if status == "VALIDATED" else ml.RISK_COLORS["HIGH"]
    active = bool(model["active"])
    st.markdown(f"""
    <div class="fg-card" style="border-top:3px solid {accent};height:100%">
      <div style="display:flex;justify-content:space-between;gap:8px;align-items:flex-start">
        <div>
          <div class="fg-kicker">{ml.CHANNELS[model['channel']]['label']}</div>
          <div style="font-family:'Space Grotesk';font-size:1.1rem;font-weight:700">{model['name']}</div>
          <div class="fg-kicker">{model['version']} · entraîné le {model['trained_at'][:10]}</div>
        </div>
        <div style="display:flex;flex-direction:column;gap:5px;align-items:flex-end">
          {theme.badge(status, status.lower())}
          {theme.badge('ACTIF', 'low') if active else theme.badge('INACTIF', 'neutral')}
        </div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:14px">
        <div><div class="fg-kicker">ROC-AUC</div><div style="font-weight:700">{model['roc_auc']:.3f}</div></div>
        <div><div class="fg-kicker">Avg. Precision</div><div style="font-weight:700">{model['auc_pr']:.3f}</div></div>
        <div><div class="fg-kicker">F1</div><div style="font-weight:700">{model['f1_score']:.3f}</div></div>
        <div><div class="fg-kicker">Précision</div><div style="font-weight:700">{model['precision_score']:.3f}</div></div>
        <div><div class="fg-kicker">Rappel</div><div style="font-weight:700">{model['recall_score']:.3f}</div></div>
        <div><div class="fg-kicker">Seuil F1</div><div style="font-weight:700">{model['threshold_f1']:.3f}</div></div>
      </div>
      <div style="margin-top:12px;font-size:.72rem;color:var(--muted);word-break:break-all">
        SHA-256 : {model['sha256'][:24]}…
      </div>
      <p style="font-size:.76rem;color:var(--muted);margin:8px 0 0 0">{model['notes'] or ''}</p>
    </div>""", unsafe_allow_html=True)


def render(ctx: dict) -> None:
    theme.page_header(
        "◈", "Registre des modèles", "Modèles Machine Learning",
        "Trois pipelines supervisés : Card Banking, Mobile Money et E-commerce Payment.",
    )
    st.info(
        "Aucune activation ni réentraînement automatique. Un modèle ne peut être activé que s'il est "
        "VALIDATED, si son artefact est intact et si un administrateur confirme l'action."
    )

    rows = services.list_models()
    model_rows = [r.to_dict() for _, r in rows.iterrows()]
    for start in range(0, len(model_rows), 3):
        chunk = model_rows[start:start + 3]
        cols = st.columns(3)
        for col, model in zip(cols, chunk):
            with col:
                _card(model)
                ok, message = services.verify_model_integrity(model)
                st.caption(("🟢 " if ok else "🔴 ") + message)
                with st.expander("Contrôles & activation"):
                    if st.button("Vérifier l'intégrité", key=f"check_{model['id']}", width="stretch"):
                        if ok:
                            st.success(message)
                        else:
                            services.register_failed_check(model["id"], ctx["user"]["email"],
                                                           ctx["role"], message)
                            st.error(message)
                    can_activate = (model["status"] == "VALIDATED" and not bool(model["active"]) and ok)
                    confirm = st.checkbox("Confirmer l'activation", key=f"confirm_model_{model['id']}",
                                          disabled=not can_activate)
                    if st.button("Activer ce modèle", type="primary", key=f"activate_{model['id']}",
                                 disabled=not (can_activate and confirm), width="stretch"):
                        try:
                            services.activate_model(model["id"], ctx["user"]["email"], ctx["role"])
                            st.success(f"{model['name']} activé pour le canal.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
                    if model["status"] != "VALIDATED":
                        st.warning("Activation bloquée : conditions de validation non remplies.")

    theme.section("Comparaison des performances", "Average Precision = AUC-PR")
    chart = pd.DataFrame({
        "Modèle": rows["name"] + " · " + rows["channel"].map(
            {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        "Average Precision": rows["auc_pr"],
        "ROC-AUC": rows["roc_auc"],
        "Statut": rows["status"],
    })
    fig = px.bar(
        chart.melt(id_vars=["Modèle", "Statut"], value_vars=["Average Precision", "ROC-AUC"],
                   var_name="Métrique", value_name="Valeur"),
        x="Modèle", y="Valeur", color="Métrique", barmode="group",
        color_discrete_sequence=[theme.PRIMARY, theme.CYAN],
    )
    fig.update_layout(height=340, title="Performances du registre", xaxis_title="")
    st.plotly_chart(theme.style_fig(fig), width="stretch")

    theme.section("Détail du registre")
    st.dataframe(
        rows[["channel", "name", "version", "status", "roc_auc", "auc_pr", "precision_score",
              "recall_score", "f1_score", "threshold_f1", "trained_at", "active"]],
        width="stretch", hide_index=True,
    )
    st.caption(
        "Les métriques sont calculées sur le jeu de test temporel du canal. "
        "Les seuils F1/F2 sont calibrés sur la validation, jamais sur le test."
    )

    theme.section("Candidats expérimentaux", "Non déployés — aucune activation possible")
    candidates = []
    for channel in ml.CHANNELS:
        art = ml.load_artifact(channel)
        for row in art.get("comparaison_modeles", []):
            name = row.get("Modèle") or row.get("Modele") or "Candidat"
            if name == art["model_nom"]:
                continue
            candidates.append({
                "Canal": ml.CHANNELS[channel]["label"],
                "Candidat": name,
                "AUC-PR validation": round(float(row["AUC-PR val"]), 4),
                "Rappel": round(float(row["rappel"]), 4),
                "Précision": round(float(row["precision"]), 4),
                "F1": round(float(row["f1"]), 4),
                "Statut": "EXPERIMENTAL — non déployé",
            })
    if candidates:
        st.dataframe(pd.DataFrame(candidates), width="stretch", hide_index=True)
        st.caption(
            "Ces candidats ont été évalués pendant l'entraînement mais ne disposent d'aucun artefact "
            "de production enregistré. Leur activation est donc impossible depuis cette interface."
        )
    else:
        theme.empty("Aucun candidat expérimental enregistré.")
