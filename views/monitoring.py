"""Page Surveillance : santé des modèles, dérive et intégrité des artefacts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import db, ml, services
from ui import theme


def _drift(channel: str, period: int) -> tuple[float | None, float | None, int]:
    current = db.query_df(
        "SELECT probability FROM transactions WHERE channel = ? AND occurred_at >= datetime('now', ?)",
        (channel, f"-{period} days"),
    )["probability"].to_numpy(float)
    reference = np.asarray(ml.load_artifact(channel)["eval_proba"], dtype=float)
    if len(current) < 30:
        return None, None, len(current)
    try:
        from scipy.stats import ks_2samp
        stat, pvalue = ks_2samp(current, reference)
        return float(stat), float(pvalue), len(current)
    except Exception:
        return None, None, len(current)


def render(ctx: dict) -> None:
    theme.page_header(
        "◉", "Observabilité", "Surveillance des modèles",
        "Performances, seuils, intégrité des artefacts et dérive des scores en production.",
    )
    models = services.list_models()
    checks = [services.verify_model_integrity(m) for _, m in models.iterrows()]
    ok_count = sum(1 for ok, _ in checks if ok)
    active = int(models["active"].sum())
    avg_ap = float(models.loc[models["status"] == "VALIDATED", "auc_pr"].mean())

    theme.stat_grid([
        {"label": "Modèles actifs", "value": f"{active} / 3", "icon": "◈",
         "accent": theme.PRIMARY, "delta": "Un modèle par canal"},
        {"label": "Average Precision moyenne", "value": f"{avg_ap:.3f}", "icon": "◎",
         "accent": theme.CYAN, "delta": "Modèles validés (test temporel)"},
        {"label": "Intégrité des artefacts", "value": f"{ok_count} / {len(models)}", "icon": "🛡",
         "accent": ml.RISK_COLORS["LOW"], "delta": "Empreintes SHA-256 vérifiées"},
        {"label": "Réentraînement automatique", "value": "Désactivé", "icon": "⊘",
         "accent": ml.RISK_COLORS["MEDIUM"], "delta": "Action manuelle uniquement"},
    ])

    theme.section("État par canal", "Dérive = test KS entre scores courants et référence")
    rows = []
    for channel in ml.CHANNELS:
        model = services.get_active_model(channel)
        stat, pvalue, n = _drift(channel, ctx["period"])
        if stat is None:
            drift = "Données insuffisantes"
        elif pvalue is not None and pvalue < 0.01 and stat > 0.15:
            drift = "Dérive marquée"
        elif pvalue is not None and pvalue < 0.05:
            drift = "Dérive légère"
        else:
            drift = "Stable"
        ok, _ = services.verify_model_integrity(model) if model else (False, "")
        rows.append({
            "Canal": ml.CHANNELS[channel]["label"],
            "Modèle actif": model["name"] if model else "—",
            "Version": model["version"] if model else "—",
            "Average Precision": model["auc_pr"] if model else None,
            "Seuil F1": model["threshold_f1"] if model else None,
            "Transactions (période)": n,
            "Dérive": drift,
            "Intégrité": "Conforme" if ok else "Non vérifiée",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    c1, c2 = st.columns([1.3, 1])
    with c1:
        theme.section("Distribution des scores", "Production vs référence du modèle")
        channel = st.selectbox(
            "Canal analysé", list(ml.CHANNELS),
            format_func=lambda c: ml.CHANNELS[c]["label"], key="monitor_channel",
        )
        current = db.query_df(
            "SELECT score FROM transactions WHERE channel = ? AND occurred_at >= datetime('now', ?)",
            (channel, f"-{ctx['period']} days"),
        )["score"].to_numpy(float)
        reference = ml.score_from_probability(channel, ml.load_artifact(channel)["eval_proba"])
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=reference, name="Référence", nbinsx=30,
                                   marker_color="rgba(6,182,212,.55)", histnorm="probability"))
        fig.add_trace(go.Histogram(x=current, name="Production", nbinsx=30,
                                   marker_color="rgba(37,99,235,.65)", histnorm="probability"))
        fig.update_layout(barmode="overlay", height=330, title="Score de risque (0-100)",
                          xaxis_title="Score", yaxis_title="Densité")
        st.plotly_chart(theme.style_fig(fig), width="stretch")
        stat, pvalue, n = _drift(channel, ctx["period"])
        if stat is not None:
            st.caption(f"Test KS : statistique {stat:.3f}, p-value {pvalue:.4f} sur {n} transactions. "
                       "Une dérive ne déclenche aucun réentraînement automatique.")
    with c2:
        theme.section("Contrôles de sécurité", "Registre des modèles")
        if st.button("Vérifier tous les artefacts", type="primary", key="verify_all", width="stretch"):
            failures = 0
            for _, model in models.iterrows():
                ok, message = services.verify_model_integrity(model.to_dict())
                if not ok:
                    failures += 1
                    services.register_failed_check(model["id"], ctx["user"]["email"],
                                                   ctx["role"], message)
            db.record_audit(ctx["user"]["email"], ctx["role"], "MODELS_INTEGRITY_CHECKED",
                            "model/artifacts", {"checked": len(models), "failures": failures})
            st.success(f"{len(models) - failures} artefact(s) conforme(s), {failures} anomalie(s).")
            st.rerun()
        for (_, model), (ok, message) in zip(models.iterrows(), checks):
            st.markdown(f"""
            <div class="fg-list-item">
              <div class="l"><span class="t">{model['name']}</span>
              <span class="s">{ml.CHANNELS[model['channel']]['label']} · {message}</span></div>
              {theme.badge('CONFORME' if ok else 'ANOMALIE', 'low' if ok else 'critical')}
            </div>""", unsafe_allow_html=True)

    theme.section("Alertes et incidents liés aux modèles")
    incidents = services.incidents_df()
    incidents = incidents[incidents["title"].str.contains("modèle|artefact|drift|faux positifs",
                                                          case=False, na=False)]
    if incidents.empty:
        theme.empty("Aucun incident lié aux modèles.")
    else:
        for _, inc in incidents.iterrows():
            st.markdown(f"""
            <div class="fg-list-item">
              <div class="l"><span class="t">{inc['code']} · {inc['title']}</span>
              <span class="s">{inc['created_at']} · responsable {inc['owner']}</span></div>
              <div style="display:flex;gap:6px">
                {theme.risk_badge(inc['severity'])}
                {theme.badge(inc['status'], inc['status'].lower())}
              </div>
            </div>""", unsafe_allow_html=True)
