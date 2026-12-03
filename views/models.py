"""Page Modèles ML : registre, performances et activation contrôlée."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core import auth, ml, services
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
          <div class="fg-kicker">{model['version']} · {theme.t('models.trained')} {model['trained_at'][:10]}</div>
        </div>
        <div style="display:flex;flex-direction:column;gap:5px;align-items:flex-end">
          {theme.badge(theme.status_label(status), status.lower())}
          {theme.badge(theme.t('models.active'), 'low') if active
           else theme.badge(theme.t('models.inactive'), 'neutral')}
        </div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:14px">
        <div><div class="fg-kicker">ROC-AUC</div><div style="font-weight:700">{model['roc_auc']:.3f}</div></div>
        <div><div class="fg-kicker">Avg. Precision</div><div style="font-weight:700">{model['auc_pr']:.3f}</div></div>
        <div><div class="fg-kicker">F1</div><div style="font-weight:700">{model['f1_score']:.3f}</div></div>
        <div><div class="fg-kicker">{theme.t('models.precision')}</div><div style="font-weight:700">{model['precision_score']:.3f}</div></div>
        <div><div class="fg-kicker">{theme.t('models.recall')}</div><div style="font-weight:700">{model['recall_score']:.3f}</div></div>
        <div><div class="fg-kicker">{theme.t('models.threshold')}</div><div style="font-weight:700">{model['threshold_f1']:.3f}</div></div>
      </div>
      <div style="margin-top:12px;font-size:.72rem;color:var(--muted);word-break:break-all">
        SHA-256 : {model['sha256'][:24]}…
      </div>
      <p style="font-size:.76rem;color:var(--muted);margin:8px 0 0 0">{model['notes'] or ''}</p>
    </div>""", unsafe_allow_html=True)


def render(ctx: dict) -> None:
    theme.page_header(
        "◈", theme.t("models.eyebrow"), theme.t("page.models.title"),
        theme.t("page.models.subtitle"),
    )
    st.info(theme.t("models.info"))

    rows = services.list_models()
    model_rows = [r.to_dict() for _, r in rows.iterrows()]
    can_activate = auth.has_perm(ctx["user"], "models.activate")
    for start in range(0, len(model_rows), 3):
        chunk = model_rows[start:start + 3]
        cols = st.columns(3)
        for col, model in zip(cols, chunk):
            with col:
                _card(model)
                ok, message = services.verify_model_integrity(model)
                st.caption(("🟢 " if ok else "🔴 ") + message)
                with st.expander(theme.t("models.controls")):
                    if st.button(theme.t("models.integrity"), key=f"check_{model['id']}",
                                 width="stretch"):
                        if ok:
                            st.success(message)
                        else:
                            services.register_failed_check(model["id"], ctx["user"]["email"],
                                                           ctx["role"], message)
                            st.error(message)
                    allowed = (model["status"] == "VALIDATED" and not bool(model["active"])
                               and ok and can_activate)
                    confirm = st.checkbox(theme.t("models.confirm_activation"),
                                          key=f"confirm_model_{model['id']}",
                                          disabled=not allowed)
                    if st.button(theme.t("models.activate"), type="primary",
                                 key=f"activate_{model['id']}",
                                 disabled=not (allowed and confirm), width="stretch"):
                        try:
                            services.activate_model(model["id"], ctx["user"]["email"], ctx["role"])
                            st.success(theme.t("models.activated", name=model["name"]))
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
                    if model["status"] != "VALIDATED":
                        st.warning(theme.t("models.blocked"))

    theme.section(theme.t("models.comparison"), "Average Precision = AUC-PR")
    chart = pd.DataFrame({
        theme.t("models.metric"): rows["name"] + " · " + rows["channel"].map(
            {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        "Average Precision": rows["auc_pr"],
        "ROC-AUC": rows["roc_auc"],
        theme.t("models.status"): rows["status"].map(theme.status_label),
    })
    measure = theme.t("models.measure")
    fig = px.bar(
        chart.melt(id_vars=[theme.t("models.metric"), theme.t("models.status")],
                   value_vars=["Average Precision", "ROC-AUC"],
                   var_name=measure, value_name=theme.t("models.value")),
        x=measure, y=theme.t("models.value"),
        color=measure, barmode="group",
        color_discrete_sequence=[theme.PRIMARY, theme.CYAN],
    )
    fig.update_layout(height=340, title=theme.t("models.performance_title"), xaxis_title="")
    st.plotly_chart(theme.style_fig(fig), width="stretch")

    theme.section(theme.t("models.detail"))
    display = rows[["channel", "name", "version", "status", "roc_auc", "auc_pr",
                    "precision_score", "recall_score", "f1_score", "threshold_f1",
                    "trained_at", "active"]].copy()
    display["channel"] = display["channel"].map(
        {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS})
    display["status"] = display["status"].map(theme.status_label)
    st.dataframe(display, width="stretch", hide_index=True)
    st.caption(theme.t("models.note"))

    theme.section(theme.t("models.candidates"))
    candidates = []
    for channel in ml.CHANNELS:
        art = ml.load_artifact(channel)
        for row in art.get("comparaison_modeles", []):
            name = row.get("Modèle") or row.get("Modele") or "Candidat"
            if name == art["model_nom"]:
                continue
            candidates.append({
                theme.t("models.channel"): ml.CHANNELS[channel]["label"],
                theme.t("models.candidate"): name,
                theme.t("models.candidate_auc"): round(float(row["AUC-PR val"]), 4),
                theme.t("models.recall"): round(float(row["rappel"]), 4),
                theme.t("models.precision"): round(float(row["precision"]), 4),
                "F1": round(float(row["f1"]), 4),
                theme.t("models.status"): theme.t("models.experimental"),
            })
    if candidates:
        st.dataframe(pd.DataFrame(candidates), width="stretch", hide_index=True)
        st.caption(theme.t("models.candidates_note"))
    else:
        theme.empty(theme.t("models.empty"))
