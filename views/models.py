"""Page Modèles ML : registre, performances et activation contrôlée."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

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


def _cv_panel(channel: str, art: dict, prevalence: float) -> None:
    cv = ml.cv_results_frame(channel)
    if cv.empty:
        st.info(theme.t("models.eval_no_cv"))
        return
    resume = (
        cv.groupby("modele")
        .agg(
            auc_pr_moyen=("auc_pr", "mean"), auc_pr_ecart=("auc_pr", "std"),
            f1_moyen=("f1", "mean"), f1_ecart=("f1", "std"),
            plis=("pli", "count"),
        )
        .reset_index().sort_values("auc_pr_moyen", ascending=False)
    )
    resume["retenu"] = np.where(resume["modele"] == art["model_nom"], "✅ " +
                                theme.t("models.eval_retained"), "")
    tableau = pd.DataFrame({
        theme.t("models.eval_model"): resume["modele"],
        theme.t("models.eval_auc"): resume["auc_pr_moyen"].map(lambda v: f"{v:.3f}"),
        theme.t("models.eval_std"): resume["auc_pr_ecart"].map(lambda v: f"± {v:.3f}"),
        theme.t("models.eval_f1"): resume["f1_moyen"].map(lambda v: f"{v:.3f}"),
        theme.t("models.eval_f1_std"): resume["f1_ecart"].map(lambda v: f"± {v:.3f}"),
        theme.t("models.eval_folds"): resume["plis"],
        theme.t("models.eval_retained"): resume["retenu"],
    })
    st.dataframe(tableau, width="stretch", hide_index=True)

    fig = go.Figure(go.Bar(
        x=resume["modele"], y=resume["auc_pr_moyen"],
        error_y=dict(type="data", array=resume["auc_pr_ecart"].fillna(0), visible=True),
        marker_color=[
            ml.RISK_COLORS["LOW"] if name == art["model_nom"] else theme.PRIMARY
            for name in resume["modele"]
        ],
        text=[f"{v:.3f}" for v in resume["auc_pr_moyen"]], textposition="outside",
    ))
    fig.add_hline(
        y=prevalence, line_dash="dot", line_color=ml.RISK_COLORS["CRITICAL"],
        annotation_text=f"{theme.t('models.eval_chance')} {prevalence:.3f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=theme.t("models.eval_chart_title"),
        yaxis_title="AUC-PR", xaxis_title="",
        height=360, margin=dict(t=50, b=10),
    )
    st.plotly_chart(theme.style_fig(fig), width="stretch")
    st.caption(theme.t("models.eval_cv_note"))


def _threshold_panel(channel: str, art: dict, frame: pd.DataFrame) -> None:
    y = frame["y"].to_numpy(dtype=int)
    proba = frame["proba"].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        st.info(theme.t("models.eval_single_class"))
        return
    defaut = float(art["best_threshold_f1"])
    cle = f"eval_threshold_{channel}"
    plancher = float(max(1e-7, min(defaut / 10, float(np.quantile(proba, 0.01)) or defaut)))
    plafond = float(min(1.0, max(defaut * 10, float(np.quantile(proba, 0.999)), 0.05)))
    plafond = max(plafond, min(1.0, defaut * 1.01))
    log_min, log_max = np.log10(plancher), np.log10(plafond)
    log_defaut = float(np.clip(np.log10(max(defaut, 1e-9)), log_min, log_max))
    if cle not in st.session_state:
        st.session_state[cle] = log_defaut
    st.session_state[cle] = float(
        np.clip(st.session_state[cle], log_min, log_max)
    )

    c1, c2 = st.columns([3, 1])
    with c1:
        log_seuil = st.slider(
            theme.t("models.eval_threshold"),
            min_value=float(log_min), max_value=float(log_max),
            step=max(0.001, (log_max - log_min) / 400), key=cle,
            format="log10 = %.3f",
            help=theme.t("models.eval_threshold_help"),
        )
    with c2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if st.button(theme.t("models.eval_reset"), width="stretch", key=f"reset_{channel}"):
            st.session_state[cle] = log_defaut
            st.rerun()
    seuil = float(10 ** log_seuil)
    st.caption(theme.t("models.eval_threshold_value", value=f"{seuil:.5f}"))

    pred = (proba >= seuil).astype(int)
    precision = float(precision_score(y, pred, zero_division=0))
    rappel = float(recall_score(y, pred, zero_division=0))
    f1 = float(f1_score(y, pred, zero_division=0))
    alertes = int(pred.sum())
    matrice = confusion_matrix(y, pred, labels=[0, 1])

    cols = st.columns(5)
    cols[0].metric(theme.t("models.precision"), f"{precision:.3f}")
    cols[1].metric(theme.t("models.recall"), f"{rappel:.3f}")
    cols[2].metric("F1", f"{f1:.3f}")
    cols[3].metric(theme.t("dashboard.eval_alerts"), alertes)
    cols[4].metric(theme.t("models.eval_seuil_courant"), f"{seuil:.4f}")

    courbe_precision, courbe_rappel, _ = precision_recall_curve(y, proba)
    hasard = float(y.mean())
    ap = float(average_precision_score(y, proba))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=courbe_rappel, y=courbe_precision, mode="lines",
        name=theme.t("models.eval_pr_curve"),
        line=dict(color=theme.CYAN, width=2.4),
        fill="tozeroy", fillcolor="rgba(6,182,212,0.08)",
    ))
    fig.add_hline(
        y=hasard, line_dash="dot", line_color=ml.RISK_COLORS["CRITICAL"],
        annotation_text=f"{theme.t('models.eval_chance')} {hasard:.3f}",
        annotation_position="bottom right",
    )
    fig.add_trace(go.Scatter(
        x=[rappel], y=[precision], mode="markers",
        name=theme.t("models.eval_current"),
        marker=dict(size=13, color=ml.RISK_COLORS["HIGH"],
                    line=dict(color="white", width=2)),
    ))
    fig.update_layout(
        title=f"{theme.t('models.eval_pr_title')} · AUC-PR = {ap:.3f}",
        xaxis_title=theme.t("models.recall"), yaxis_title=theme.t("models.precision"),
        height=380, margin=dict(t=50, b=10),
    )
    st.plotly_chart(theme.style_fig(fig), width="stretch")

    labels = [theme.t("models.eval_negative"), theme.t("models.eval_positive")]
    matrice_df = pd.DataFrame(matrice, index=labels, columns=labels)
    st.caption(theme.t("models.eval_confusion"))
    st.dataframe(matrice_df, width="stretch")


def _evaluation_panel(channel: str) -> None:
    art = ml.load_artifact(channel)
    frame = ml.eval_dataframe(channel)
    meta = ml.eval_meta(channel)
    y = frame["y"].to_numpy(dtype=int)
    n = int(meta.get("n", len(y)))
    n_fraudes = int(meta.get("n_fraudes", int(y.sum())))
    grouped = bool(meta.get("grouped"))

    cols = st.columns(4)
    cols[0].metric(theme.t("models.eval_test_size"), f"{n:,}".replace(",", " "))
    cols[1].metric(theme.t("models.eval_frauds"), f"{n_fraudes:,}".replace(",", " "))
    cols[2].metric(
        theme.t("models.eval_clients"),
        int(meta.get("n_clients", 0)) if grouped else "—",
    )
    cols[3].metric(
        theme.t("models.eval_prevalence"),
        f"{float(meta.get('prevalence', 0.0)) * 100:.2f} %",
    )
    st.caption(
        theme.t("models.eval_grouped") if grouped else theme.t("models.eval_temporal")
    )
    if n_fraudes < 50:
        st.warning(theme.t("models.eval_warning", n=n_fraudes))

    theme.section(theme.t("models.eval_cv_title"), theme.t("models.eval_cv_hint"))
    prevalence = float(meta.get("prevalence", float(y.mean()) if len(y) else 0.0))
    _cv_panel(channel, art, prevalence)

    theme.section(theme.t("models.eval_threshold_title"), theme.t("models.eval_threshold_hint"))
    _threshold_panel(channel, art, frame)


def render(ctx: dict) -> None:
    theme.page_header(
        "◈", theme.t("models.eyebrow"), theme.t("page.models.title"),
        theme.t("page.models.subtitle"),
    )
    st.info(theme.t("models.info"))

    theme.section(theme.t("models.eval_title"), theme.t("models.eval_hint"))
    eval_channel = st.selectbox(
        theme.t("models.eval_channel"), list(ml.CHANNELS),
        format_func=lambda c: ml.CHANNELS[c]["label"],
        key="eval_channel", index=list(ml.CHANNELS).index("bank_transaction")
        if "bank_transaction" in ml.CHANNELS else 0,
    )
    _evaluation_panel(eval_channel)
    st.divider()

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
