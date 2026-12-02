"""Panneau de détail d'une transaction, partagé par plusieurs pages."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from core import ml, services
from ui import theme


def _features(tx: dict) -> dict:
    try:
        return json.loads(tx.get("features_json") or "{}")
    except Exception:
        return {}


def transaction_panel(tx: dict, compact: bool = False) -> None:
    channel = tx["channel"]
    meta = ml.CHANNELS[channel]
    feats = _features(tx)
    signals, explanation = ml.explain(channel, feats, tx["decision"])
    level = tx["risk_level"]

    c1, c2, c3 = st.columns([1.25, 1, 1])
    with c1:
        st.markdown(f"""
        <div class="fg-score-hero">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">
            <div>
              <div class="fg-kicker">{meta['label']} · {tx['external_id']}</div>
              <div class="score" style="color:{ml.RISK_COLORS[level]}">{tx['score']:.0f}<small>/100</small></div>
              <div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap">
                {theme.risk_badge(level)}
                {theme.decision_badge(tx['decision'])}
              </div>
            </div>
            <div style="text-align:right">
              <div class="fg-kicker">Montant</div>
              <div style="font-weight:700;font-size:1.05rem">{tx['amount']:,.2f} $</div>
            </div>
          </div>
          <div style="margin-top:14px;font-size:.78rem;color:var(--muted)">
            Modèle {tx['model_name']} · {tx['model_version']} · Réf. {tx['explanation_ref']}
          </div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.plotly_chart(theme.gauge(float(tx["score"]), channel, height=230), width="stretch")
    with c3:
        st.markdown(f"""
        <div class="fg-card" style="height:100%">
          <div class="fg-kicker">Recommandation du modèle</div>
          <div style="font-family:'Space Grotesk';font-size:1.5rem;font-weight:700;margin:4px 0 8px 0">
            {tx['decision']}
          </div>
          <p style="font-size:.84rem;color:var(--muted);margin:0">{explanation}</p>
        </div>""", unsafe_allow_html=True)

    c4, c5 = st.columns([1, 1])
    with c4:
        theme.section("Signaux ayant contribué au score", "Poids relatif")
        if not signals:
            theme.empty("Aucun signal disponible.")
        else:
            max_impact = max(s["impact"] for s in signals) or 1
            html = []
            for s in signals:
                width = max(6, s["impact"] / max_impact * 100)
                html.append(f"""
                <div class="fg-signal">
                  <span class="nm">{s['signal']}</span>
                  <div style="width:120px;background:var(--surface2);border-radius:3px">
                    <div class="bar" style="width:{width}%"></div>
                  </div>
                  <span class="vl">{s['impact']:.0f}%</span>
                </div>""")
            st.markdown("".join(html), unsafe_allow_html=True)
            st.caption("Signaux explicatifs : importance du modèle × écart au comportement de référence du canal.")
    with c5:
        theme.section("Contexte & historique")
        try:
            preview = json.loads(tx.get("preview_json") or "{}")
        except Exception:
            preview = {}
        if preview:
            st.markdown(
                " · ".join(f"**{k}** : {v}" for k, v in preview.items() if v is not None),
                unsafe_allow_html=True,
            )
        st.caption(
            f"Transaction survenue le {tx['occurred_at']} (UTC). "
            "Aucune donnée personnelle brute n'est conservée dans le journal."
        )
        hist = services.transaction_history(channel, limit=5)
        if hist.empty:
            theme.empty("Pas d'historique.")
        else:
            for _, h in hist.iterrows():
                st.markdown(f"""
                <div class="fg-list-item">
                  <div class="l"><span class="t">{h['external_id']}</span>
                  <span class="s">{h['occurred_at']} · {h['amount']:,.0f} $</span></div>
                  {theme.risk_badge(h['risk_level'])}
                </div>""", unsafe_allow_html=True)
