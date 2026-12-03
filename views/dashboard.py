"""Tableau de bord principal — supervision temps réel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from core import db, ml
from ui import theme


@st.cache_data(show_spinner=False, ttl=300)
def _eval_frame(channel: str) -> pd.DataFrame:
    return ml.eval_dataframe(channel)


def _eval_section() -> None:
    theme.section(theme.t("dashboard.eval_title"), theme.t("dashboard.eval_hint"))
    channels = list(ml.CHANNELS)
    defaut = channels.index("bank_transaction") if "bank_transaction" in channels else 0
    channel = st.selectbox(
        theme.t("dashboard.eval_channel"), channels,
        format_func=lambda c: ml.CHANNELS[c]["label"], index=defaut,
        key="dashboard_eval_channel",
    )
    art = ml.load_artifact(channel)
    frame = _eval_frame(channel)
    meta = ml.eval_meta(channel)
    if frame.empty:
        theme.empty(theme.t("dashboard.eval_no_data"))
        return
    y = frame["y"].to_numpy(dtype=int)
    proba = frame["proba"].to_numpy(dtype=float)
    seuil = float(art["best_threshold_f1"])
    pred = (proba >= seuil).astype(int)
    prevalence = float(meta.get("prevalence", y.mean() if len(y) else 0.0))
    ap = float(average_precision_score(y, proba)) if len(np.unique(y)) > 1 else 0.0
    rappel = float(recall_score(y, pred, zero_division=0))
    precision = float(precision_score(y, pred, zero_division=0))
    f1 = float(f1_score(y, pred, zero_division=0))
    alertes = int(pred.sum())
    n_fraudes = int(meta.get("n_fraudes", int(y.sum())))
    retrouvees = int(((pred == 1) & (y == 1)).sum())
    ratio = ap / prevalence if prevalence > 0 else 0.0

    theme.stat_grid([
        {"label": theme.t("dashboard.eval_auc"), "value": f"{ap:.3f}", "icon": "◫",
         "accent": theme.CYAN,
         "delta": theme.t("dashboard.eval_auc_delta", ratio=f"{ratio:.1f}", prev=f"{prevalence * 100:.1f}")},
        {"label": theme.t("models.recall"), "value": f"{rappel * 100:.0f} %", "icon": "◎",
         "accent": ml.RISK_COLORS["LOW"],
         "delta": theme.t("dashboard.eval_recall_delta", found=retrouvees, total=n_fraudes)},
        {"label": theme.t("models.precision"), "value": f"{precision * 100:.0f} %", "icon": "△",
         "accent": theme.PRIMARY,
         "delta": theme.t("dashboard.eval_precision_delta", alerts=alertes)},
        {"label": "F1", "value": f"{f1:.3f}", "icon": "⚖",
         "accent": ml.RISK_COLORS["HIGH"], "delta": theme.t("dashboard.eval_f1_delta")},
        {"label": theme.t("models.threshold"), "value": f"{seuil:.4f}", "icon": "◈",
         "accent": theme.PRIMARY, "delta": theme.t("dashboard.eval_threshold_delta")},
        {"label": theme.t("dashboard.eval_alerts"), "value": f"{alertes:,}".replace(",", " "),
         "icon": "◉", "accent": ml.RISK_COLORS["CRITICAL"],
         "delta": theme.t("dashboard.eval_alerts_delta", n=f"{len(y):,}".replace(",", " "))},
    ])
    st.caption(
        theme.t("dashboard.eval_grouped") if meta.get("grouped")
        else theme.t("dashboard.eval_temporal")
    )

    c1, c2 = st.columns([1, 1.35])
    with c1:
        theme.section(theme.t("dashboard.funnel_title"),
                      theme.t("dashboard.funnel_hint"))
        fig = go.Figure(go.Funnel(
            y=[theme.t("dashboard.funnel_tx"), theme.t("dashboard.funnel_alerts"),
               theme.t("dashboard.funnel_frauds")],
            x=[int(meta.get("n", len(y))), alertes, retrouvees],
            textinfo="value+percent initial",
            marker={"color": [theme.PRIMARY, ml.RISK_COLORS["HIGH"],
                              ml.RISK_COLORS["CRITICAL"]]},
            connector={"line": {"color": "rgba(148,163,184,0.35)"}},
        ))
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(theme.style_fig(fig), width="stretch")
        st.caption(theme.t(
            "dashboard.funnel_caption", found=retrouvees, total=n_fraudes,
            recall=f"{rappel * 100:.1f}",
        ))

    with c2:
        theme.section(theme.t("dashboard.weekly_title"),
                      theme.t("dashboard.weekly_hint"))
        if "date" in frame.columns:
            hebdo = frame.copy()
            hebdo["semaine"] = pd.to_datetime(
                hebdo["date"], errors="coerce").dt.to_period("W").dt.start_time
            hebdo["alerte"] = hebdo["proba"] >= seuil
            agg = hebdo.groupby("semaine").agg(
                transactions=("y", "size"),
                alertes=("alerte", "sum"),
                fraudes=("y", "sum"),
            ).reset_index().sort_values("semaine")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=agg["semaine"], y=agg["alertes"],
                name=theme.t("dashboard.funnel_alerts"),
                marker_color="rgba(245,158,11,0.75)",
            ))
            fig.add_trace(go.Bar(
                x=agg["semaine"], y=agg["fraudes"],
                name=theme.t("dashboard.funnel_frauds"),
                marker_color="rgba(239,68,68,0.80)",
            ))
            fig.add_trace(go.Scatter(
                x=agg["semaine"], y=agg["transactions"], mode="lines+markers",
                name=theme.t("dashboard.funnel_tx"),
                line=dict(color=theme.CYAN, width=2.2), yaxis="y2",
            ))
            fig.update_layout(
                barmode="group", height=300,
                yaxis=dict(title=theme.t("dashboard.weekly_alerts_axis")),
                yaxis2=dict(title=theme.t("dashboard.weekly_tx_axis"), overlaying="y",
                            side="right", showgrid=False),
                xaxis=dict(tickformat="%d %b %y"),
                margin=dict(t=10, b=10),
            )
            st.plotly_chart(theme.style_fig(fig), width="stretch")
        else:
            theme.empty(theme.t("dashboard.weekly_no_dates"))
        st.caption(theme.t("dashboard.weekly_hint_note"))

    theme.section(theme.t("dashboard.queue_title"), theme.t("dashboard.queue_hint"))
    if "date" in frame.columns:
        top = frame[frame["proba"] >= seuil].sort_values(
            "proba", ascending=False).head(20).copy()
        if top.empty:
            theme.empty(theme.t("dashboard.no_alerts"))
        else:
            niveaux = [
                {"LOW": theme.t("detection.risk_low"),
                 "MEDIUM": theme.t("detection.risk_medium"),
                 "HIGH": theme.t("detection.risk_high")}[ml.risk_level_from_probability(channel, p)]
                for p in top["proba"]
            ]
            affichage = pd.DataFrame({
                theme.t("dashboard.queue_client"): top["client"].astype(str),
                theme.t("common.date"): pd.to_datetime(top["date"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M"),
                theme.t("common.amount"): top["montant"].round(0),
                theme.t("common.type"): top["type"],
                theme.t("dashboard.queue_location"): top["localisation"],
                theme.t("dashboard.queue_probability"): top["proba"].round(4),
                theme.t("common.risk"): niveaux,
                theme.t("dashboard.queue_label"): top["target"],
            })
            st.dataframe(
                affichage, width="stretch", hide_index=True,
                column_config={
                    theme.t("dashboard.queue_probability"): st.column_config.ProgressColumn(
                        theme.t("dashboard.queue_probability"), min_value=0.0, max_value=1.0,
                        format="%.2f",
                    ),
                    theme.t("common.amount"): st.column_config.NumberColumn(
                        theme.t("common.amount"), format="%.0f"
                    ),
                },
            )
            st.caption(theme.t("dashboard.queue_caption"))
    else:
        alerts = db.query_df(
            """SELECT t.external_id, t.channel, t.amount, t.score, t.risk_level,
                      a.priority, a.status, a.created_at
               FROM alerts a JOIN transactions t ON t.id = a.transaction_id
               WHERE t.channel = ?
               ORDER BY t.score DESC LIMIT 20""", (channel,),
        )
        if alerts.empty:
            theme.empty(theme.t("dashboard.no_alerts"))
        else:
            st.dataframe(alerts, width="stretch", hide_index=True)
            st.caption(theme.t("dashboard.queue_db_caption"))


def _transactions(period: int) -> pd.DataFrame:
    return db.query_df(
        "SELECT * FROM transactions WHERE occurred_at >= datetime('now', ?) ORDER BY occurred_at",
        (f"-{period} days",),
    )


def render(ctx: dict) -> None:
    period = ctx["period"]
    tx = _transactions(period)
    theme.page_header(
        "◫", theme.t("dashboard.eyebrow"), theme.t("page.dashboard.title"),
        theme.t("page.dashboard.subtitle"),
    )

    confirmed = db.scalar(
        "SELECT COUNT(*) FROM investigations WHERE classification = 'CONFIRMED_FRAUD'"
    )
    fraud_amount = db.scalar(
        """SELECT COALESCE(SUM(t.amount),0) FROM investigations i
           JOIN transactions t ON t.id = i.transaction_id
           WHERE i.classification = 'CONFIRMED_FRAUD'"""
    )
    open_alerts = db.scalar(
        "SELECT COUNT(*) FROM alerts WHERE status IN ('OPEN','ACKNOWLEDGED','INVESTIGATING')"
    )
    blocked = int((tx["decision"] == "BLOCK").sum()) if len(tx) else 0

    theme.stat_grid([
        {"label": theme.t("dashboard.kpi.transactions"),
         "value": f"{len(tx):,}".replace(",", " "),
         "icon": "⇄", "accent": theme.PRIMARY,
         "delta": theme.t("dashboard.kpi.transactions_delta", count=blocked)},
        {"label": theme.t("dashboard.kpi.confirmed"),
         "value": f"{confirmed:,}".replace(",", " "),
         "icon": "◎", "accent": ml.RISK_COLORS["CRITICAL"],
         "delta": theme.t("dashboard.kpi.confirmed_delta",
                          amount=f"{fraud_amount:,.0f}".replace(",", " "))},
        {"label": theme.t("dashboard.kpi.alerts"), "value": f"{open_alerts:,}",
         "icon": "△", "accent": ml.RISK_COLORS["HIGH"],
         "delta": theme.t("dashboard.kpi.alerts_delta")},
        {"label": theme.t("dashboard.kpi.availability"), "value": "99,98 %",
         "icon": "◉", "accent": ml.RISK_COLORS["LOW"],
         "delta": theme.t("dashboard.kpi.availability_delta")},
    ])

    _eval_section()

    theme.section(theme.t("dashboard.trend"),
                  theme.t("dashboard.trend_hint", period=period))
    if tx.empty:
        theme.empty(theme.t("dashboard.no_data"))
    else:
        daily = tx.copy()
        daily["jour"] = pd.to_datetime(daily["occurred_at"]).dt.date
        agg = daily.groupby("jour").agg(
            transactions=("id", "count"),
            blocages=("decision", lambda s: int((s == "BLOCK").sum())),
        ).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=agg["jour"], y=agg["transactions"], mode="lines",
            name=theme.t("dashboard.tx_series"),
            line=dict(color=theme.CYAN, width=2.2, shape="spline"),
            fill="tozeroy", fillcolor="rgba(6,182,212,0.10)",
        ))
        fig.add_trace(go.Bar(
            x=agg["jour"], y=agg["blocages"], name=theme.t("dashboard.blocks_series"),
            marker_color="rgba(239,68,68,0.65)", yaxis="y2",
        ))
        fig.update_layout(
            title=theme.t("dashboard.trend_title"),
            yaxis=dict(title=theme.t("dashboard.tx_axis")),
            yaxis2=dict(title=theme.t("dashboard.blocks_axis"), overlaying="y", side="right",
                        showgrid=False),
            height=330, bargap=0.5,
        )
        st.plotly_chart(theme.style_fig(fig), width="stretch")

    c1, c2 = st.columns([1, 1.25])
    with c1:
        theme.section(theme.t("dashboard.risk"))
        if tx.empty:
            theme.empty(theme.t("dashboard.no_data"))
        else:
            counts = tx["risk_level"].value_counts().reindex(ml.RISK_ORDER, fill_value=0)
            fig = go.Figure(go.Pie(
                labels=counts.index, values=counts.values, hole=0.62,
                marker=dict(colors=[ml.RISK_COLORS[k] for k in counts.index],
                            line=dict(color="rgba(0,0,0,0)", width=2)),
                textinfo="percent", textfont=dict(size=11),
            ))
            total = int(counts.sum())
            fig.update_layout(
                annotations=[dict(
                    text=f"<b>{total}</b><br><span style='font-size:10px'>"
                         f"{theme.t('dashboard.risk_note')}</span>",
                    showarrow=False, font=dict(size=18))],
                showlegend=True, height=300, margin=dict(t=10, b=10),
            )
            st.plotly_chart(theme.style_fig(fig), width="stretch")

    with c2:
        theme.section(theme.t("dashboard.channels"))
        if tx.empty:
            theme.empty(theme.t("dashboard.no_data"))
        else:
            chan = tx.groupby(["channel", "decision"]).size().reset_index(name="n")
            labels = {c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}
            chan["canal"] = chan["channel"].map(labels)
            fig = px.bar(
                chan, x="canal", y="n", color="decision", barmode="group",
                color_discrete_map=ml.DECISION_COLORS,
                labels={"n": theme.t("dashboard.tx_axis"), "canal": ""},
                category_orders={"decision": ["ACCEPT", "REVIEW", "BLOCK"]},
            )
            fig.update_layout(height=300, title=theme.t("dashboard.channels_title"))
            st.plotly_chart(theme.style_fig(fig), width="stretch")

    c3, c4 = st.columns([1.35, 1])
    with c3:
        theme.section(theme.t("dashboard.latest_alerts"),
                      theme.t("dashboard.latest_hint"))
        alerts = db.query_df(
            """SELECT a.code, a.priority, a.status, a.created_at, t.external_id, t.channel,
                      t.amount, t.score
               FROM alerts a JOIN transactions t ON t.id = a.transaction_id
               ORDER BY CASE a.priority WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1
                        WHEN 'MEDIUM' THEN 2 ELSE 3 END, a.created_at DESC LIMIT 6"""
        )
        if alerts.empty:
            theme.empty(theme.t("dashboard.no_alerts"))
        else:
            for _, a in alerts.iterrows():
                st.markdown(f"""
                <div class="fg-list-item">
                  <div class="l">
                    <span class="t">{a['code']} · {a['external_id']}</span>
                    <span class="s">{ml.CHANNELS[a['channel']]['label']} · {a['amount']:,.0f} $ · {a['created_at']}</span>
                  </div>
                  <div style="display:flex;gap:6px;align-items:center">
                    {theme.risk_badge(a['priority'])}
                    {theme.badge(theme.status_label(a['status']), a['status'].lower())}
                  </div>
                </div>""", unsafe_allow_html=True)

    with c4:
        theme.section(theme.t("dashboard.recent_activity"),
                      theme.t("dashboard.recent_hint"))
        logs = db.query_df("SELECT actor, action, ts FROM audit_logs ORDER BY id DESC LIMIT 7")
        if logs.empty:
            theme.empty(theme.t("dashboard.no_activity"))
        else:
            for _, log in logs.iterrows():
                st.markdown(f"""
                <div class="fg-list-item">
                  <div class="l"><span class="t">{log['action'].replace('_', ' ').title()}</span>
                  <span class="s">{log['actor']}</span></div>
                  <span class="s">{log['ts'][11:16]}</span>
                </div>""", unsafe_allow_html=True)

    theme.section(theme.t("dashboard.synthesis"))
    rows = []
    for channel in ml.CHANNELS:
        sub = tx[tx["channel"] == channel] if not tx.empty else tx
        n = len(sub)
        n_block = int((sub["decision"] == "BLOCK").sum()) if n else 0
        avg = float(sub["score"].mean()) if n else 0.0
        amount = float(sub["amount"].sum()) if n else 0.0
        rows.append({
            theme.t("dashboard.col.channel"): ml.CHANNELS[channel]["label"],
            theme.t("dashboard.col.transactions"): n,
            theme.t("dashboard.col.blocks"): n_block,
            theme.t("dashboard.col.block_rate"): f"{(n_block / n * 100):.2f} %" if n else "—",
            theme.t("dashboard.col.avg_score"): round(avg, 1),
            theme.t("dashboard.col.volume"): f"{amount:,.0f} $".replace(",", " "),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(theme.t("dashboard.note"))
