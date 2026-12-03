"""Page Surveillance : santé des modèles, dérive et intégrité des artefacts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import auth, db, ml, services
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
        "◉", theme.t("monitoring.eyebrow"), theme.t("page.monitoring.title"),
        theme.t("page.monitoring.subtitle"),
    )
    models = services.list_models()
    checks = [services.verify_model_integrity(m) for _, m in models.iterrows()]
    ok_count = sum(1 for ok, _ in checks if ok)
    active = int(models["active"].sum())
    avg_ap = float(models.loc[models["status"] == "VALIDATED", "auc_pr"].mean())

    theme.stat_grid([
        {"label": theme.t("monitoring.active_models"), "value": f"{active} / 3", "icon": "◈",
         "accent": theme.PRIMARY, "delta": theme.t("monitoring.one_per_channel")},
        {"label": theme.t("monitoring.avg_ap"), "value": f"{avg_ap:.3f}", "icon": "◎",
         "accent": theme.CYAN, "delta": theme.t("monitoring.avg_ap_delta")},
        {"label": theme.t("monitoring.integrity"), "value": f"{ok_count} / {len(models)}",
         "icon": "🛡", "accent": ml.RISK_COLORS["LOW"],
         "delta": theme.t("monitoring.integrity_delta")},
        {"label": theme.t("monitoring.auto_retrain"), "value": theme.t("monitoring.disabled"),
         "icon": "⊘", "accent": ml.RISK_COLORS["MEDIUM"],
         "delta": theme.t("monitoring.retrain_delta")},
    ])

    theme.section(theme.t("monitoring.health"), theme.t("monitoring.health_hint"))
    rows = []
    for channel in ml.CHANNELS:
        model = services.get_active_model(channel)
        stat, pvalue, n = _drift(channel, ctx["period"])
        if stat is None:
            drift = theme.t("monitoring.insufficient")
        elif pvalue is not None and pvalue < 0.01 and stat > 0.15:
            drift = theme.t("monitoring.marked_drift")
        elif pvalue is not None and pvalue < 0.05:
            drift = theme.t("monitoring.light_drift")
        else:
            drift = theme.t("monitoring.stable")
        ok, _ = services.verify_model_integrity(model) if model else (False, "")
        rows.append({
            theme.t("monitoring.channel"): ml.CHANNELS[channel]["label"],
            theme.t("monitoring.active_model"): model["name"] if model else "—",
            theme.t("monitoring.version"): model["version"] if model else "—",
            theme.t("monitoring.ap"): model["auc_pr"] if model else None,
            theme.t("monitoring.threshold"): model["threshold_f1"] if model else None,
            theme.t("monitoring.tx_period"): n,
            theme.t("monitoring.drift"): drift,
            theme.t("monitoring.integrity_col"): (theme.t("monitoring.compliant") if ok
                                                  else theme.t("monitoring.unverified")),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    c1, c2 = st.columns([1.3, 1])
    with c1:
        theme.section(theme.t("monitoring.distribution"),
                      theme.t("monitoring.distribution_hint"))
        channel = st.selectbox(
            theme.t("monitoring.channel_select"), list(ml.CHANNELS),
            format_func=lambda c: ml.CHANNELS[c]["label"], key="monitor_channel",
        )
        current = db.query_df(
            "SELECT score FROM transactions WHERE channel = ? AND occurred_at >= datetime('now', ?)",
            (channel, f"-{ctx['period']} days"),
        )["score"].to_numpy(float)
        reference = ml.score_from_probability(channel, ml.load_artifact(channel)["eval_proba"])
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=reference, name=theme.t("monitoring.reference"), nbinsx=30,
                                   marker_color="rgba(6,182,212,.55)", histnorm="probability"))
        fig.add_trace(go.Histogram(x=current, name=theme.t("monitoring.production"), nbinsx=30,
                                   marker_color="rgba(37,99,235,.65)", histnorm="probability"))
        fig.update_layout(barmode="overlay", height=330, title="Score de risque (0-100)",
                          xaxis_title=theme.t("common.score"), yaxis_title="Densité")
        st.plotly_chart(theme.style_fig(fig), width="stretch")
        stat, pvalue, n = _drift(channel, ctx["period"])
        if stat is not None:
            st.caption(theme.t("monitoring.ks_note", stat=stat, pvalue=pvalue, n=n))
    with c2:
        theme.section(theme.t("monitoring.security"), theme.t("monitoring.security_hint"))
        if auth.has_perm(ctx["user"], "monitoring.check"):
            if st.button(theme.t("monitoring.verify_all"), type="primary", key="verify_all",
                         width="stretch"):
                failures = 0
                for _, model in models.iterrows():
                    ok, message = services.verify_model_integrity(model.to_dict())
                    if not ok:
                        failures += 1
                        services.register_failed_check(model["id"], ctx["user"]["email"],
                                                       ctx["role"], message)
                db.record_audit(ctx["user"]["email"], ctx["role"], "MODELS_INTEGRITY_CHECKED",
                                "model/artifacts",
                                {"checked": len(models), "failures": failures})
                st.success(theme.t("monitoring.check_result", ok=len(models) - failures,
                                   failures=failures))
                st.rerun()
        else:
            st.caption(theme.t("common.read_only"))
        for (_, model), (ok, message) in zip(models.iterrows(), checks):
            st.markdown(f"""
            <div class="fg-list-item">
              <div class="l"><span class="t">{model['name']}</span>
              <span class="s">{ml.CHANNELS[model['channel']]['label']} · {message}</span></div>
              {theme.badge(theme.t('monitoring.compliant_badge') if ok
                           else theme.t('monitoring.anomaly_badge'),
                           'low' if ok else 'critical')}
            </div>""", unsafe_allow_html=True)

    theme.section(theme.t("monitoring.model_incidents"))
    incidents = services.incidents_df()
    incidents = incidents[incidents["title"].str.contains(
        "modèle|artefact|drift|faux positifs", case=False, na=False)]
    if incidents.empty:
        theme.empty(theme.t("monitoring.no_incidents"))
    else:
        for _, inc in incidents.iterrows():
            st.markdown(f"""
            <div class="fg-list-item">
              <div class="l"><span class="t">{inc['code']} · {inc['title']}</span>
              <span class="s">{inc['created_at']} · {theme.t('monitoring.responsible')} {inc['owner']}</span></div>
              <div style="display:flex;gap:6px">
                {theme.risk_badge(inc['severity'])}
                {theme.badge(theme.status_label(inc['status']), inc['status'].lower())}
              </div>
            </div>""", unsafe_allow_html=True)
