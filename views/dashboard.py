"""Tableau de bord principal — supervision temps réel."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import db, ml
from ui import theme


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
