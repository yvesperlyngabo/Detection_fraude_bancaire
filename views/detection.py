"""Page Détection des fraudes : scoring manuel d'une transaction."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import db, ml, services
from model import sources
from ui import theme


def _result(channel: str, raw: pd.DataFrame, ctx: dict) -> None:
    art = ml.load_artifact(channel)
    feats = sources.preparer_lignes(channel, raw, art.get("etat"))
    scored = ml.score_prepared(channel, feats).iloc[0].to_dict()
    features = {k: float(v) for k, v in feats.iloc[0].to_dict().items()}
    signals, explanation = ml.explain(channel, features, scored["decision"])
    level = scored["risk_level"]
    model = services.get_active_model(channel)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        st.markdown(f"""
        <div class="fg-score-hero">
          <div class="fg-kicker">{ml.CHANNELS[channel]['label']} · évaluation instantanée</div>
          <div class="score" style="color:{ml.RISK_COLORS[level]}">{scored['score']:.0f}<small>/100</small></div>
          <div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap">
            {theme.risk_badge(level)}
            {theme.decision_badge(scored['decision'])}
          </div>
          <div style="margin-top:12px;font-size:.78rem;color:var(--muted)">
            Modèle {model['name'] if model else art['model_nom']} · {model['version'] if model else 'v1.0.0'}
          </div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.plotly_chart(theme.gauge(float(scored["score"]), channel, height=240), width="stretch")
    with c3:
        st.markdown(f"""
        <div class="fg-card" style="height:100%">
          <div class="fg-kicker">Recommandation</div>
          <div style="font-family:'Space Grotesk';font-size:1.55rem;font-weight:700;margin:4px 0 8px 0">
            {scored['decision']}
          </div>
          <p style="font-size:.83rem;color:var(--muted);margin:0">{explanation}</p>
        </div>""", unsafe_allow_html=True)

    c4, c5 = st.columns([1.1, 1])
    with c4:
        theme.section("Signaux contributifs", "Explication du score")
        if signals:
            for s in signals:
                st.markdown(f"""
                <div class="fg-signal">
                  <span class="nm">{s['signal']}</span>
                  <div style="width:140px;background:var(--surface2);border-radius:3px">
                    <div class="bar" style="width:{max(6, s['impact'])}%"></div>
                  </div>
                  <span class="vl">{s['impact']:.0f}%</span>
                </div>""", unsafe_allow_html=True)
        else:
            theme.empty("Aucun signal marquant.")
    with c5:
        theme.section("Décision analyste", "Aucune action automatique")
        st.caption(
            "La recommandation du modèle n'est jamais appliquée automatiquement. "
            "Enregistrez la transaction pour créer une alerte et lancer une investigation."
        )
        if st.button("Enregistrer et créer une alerte", type="primary", key="save_detection",
                     disabled=scored["decision"] == "ACCEPT"):
            tx_id = services.insert_transaction(
                external_id=f"TX-SIM-{db.new_id()[:8]}",
                channel=channel,
                amount=float(raw[ml.CHANNELS[channel]["amount_col"]].iloc[0]),
                score=float(scored["score"]),
                probability=float(scored["probability"]),
                risk_level=level,
                decision=scored["decision"],
                occurred_at=db.now(),
                model=model or {"name": art["model_nom"], "version": "v1.0.0"},
                features=features,
                preview={"source": "saisie manuelle"},
            )
            tx = services.get_transaction(tx_id)
            services.create_alert(tx, ctx["user"]["email"], ctx["role"])
            db.record_audit(ctx["user"]["email"], ctx["role"], "MANUAL_SCORING", tx["external_id"],
                            {"decision": scored["decision"], "score": scored["score"]})
            st.success(f"Transaction {tx['external_id']} enregistrée et alerte générée.")


def _form_card(ctx: dict) -> None:
    with st.form("form_card"):
        c1, c2, c3 = st.columns(3)
        montant = c1.number_input("Montant ($)", min_value=0.0, value=250.0, step=10.0)
        heure = c2.slider("Heure de la transaction", 0, 23, 14)
        jour = c3.number_input("Jour (secondes depuis le début)", min_value=0, value=86400, step=3600)
        with st.expander("Composantes PCA V1 à V28"):
            texte = st.text_area(
                "28 valeurs séparées par des virgules",
                value=", ".join(["0"] * 28), label_visibility="collapsed",
            )
        submitted = st.form_submit_button("Analyser la transaction", type="primary")
    if not submitted:
        return
    try:
        valeurs = [float(x.strip()) for x in texte.split(",") if x.strip() != ""]
    except ValueError:
        st.error("Les composantes PCA doivent être numériques.")
        return
    if len(valeurs) != 28:
        st.error("Il faut exactement 28 valeurs pour V1 à V28.")
        return
    ligne = {"Time": heure * 3600, "Amount": montant}
    ligne.update({f"V{i}": valeurs[i - 1] for i in range(1, 29)})
    _result("card_banking", pd.DataFrame([ligne]), ctx)


def _form_mobile(ctx: dict) -> None:
    types = ml.load_artifact("mobile_money")["etat"].get("types") or [
        "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    with st.form("form_mobile"):
        c1, c2, c3 = st.columns(3)
        montant = c1.number_input("Montant ($)", min_value=0.0, value=12_000.0, step=1_000.0)
        step = c2.number_input("Pas de temps (1-743)", min_value=1, max_value=743, value=320)
        type_tx = c3.selectbox("Type d'opération", types)
        submitted = st.form_submit_button("Analyser la transaction", type="primary")
    if submitted:
        _result("mobile_money",
                pd.DataFrame([{"step": step, "type": type_tx, "amount": montant}]), ctx)


def _form_ecommerce(ctx: dict) -> None:
    etat = ml.load_artifact("ecommerce")["etat"]
    categories = etat.get("categories", [])
    marchands = etat.get("marchands", [])
    with st.form("form_ecom"):
        c1, c2, c3 = st.columns(3)
        montant = c1.number_input("Montant ($)", min_value=0.0, value=90.0, step=5.0)
        categorie = c2.selectbox("Catégorie", categories)
        marchand = c3.selectbox("Marchand", marchands + ["Autre"])
        c4, c5, c6, c7 = st.columns(4)
        age = c4.number_input("Âge", 18, 100, 35)
        distance = c5.number_input("Distance client-marchand (km)", 0.0, 20_000.0, 15.0, step=5.0)
        population = c6.number_input("Population de la ville", 0, 10_000_000, 80_000, step=10_000)
        heure = c7.slider("Heure", 0, 23, 21)
        submitted = st.form_submit_button("Analyser la transaction", type="primary")
    if not submitted:
        return
    date = pd.Timestamp("2020-07-15") + pd.Timedelta(hours=int(heure))
    unix = int(date.timestamp())
    ligne = {
        "trans_date_trans_time": date.strftime("%Y-%m-%d %H:%M:%S"),
        "merchant": marchand if marchand != "Autre" else "__marchand_inconnu__",
        "category": categorie,
        "amt": montant,
        "dob": (date - pd.Timedelta(days=age * 365.25)).strftime("%Y-%m-%d"),
        "city_pop": population,
        "lat": 0.0, "long": 0.0, "merch_lat": 0.0,
        "merch_long": distance / 111.32,
        "unix_time": unix,
    }
    _result("ecommerce", pd.DataFrame([ligne]), ctx)


def render(ctx: dict) -> None:
    theme.page_header(
        "◎", "Moteur de détection", "Détection des fraudes",
        "Score de risque, niveau, recommandation et signaux explicatifs pour une transaction.",
    )
    st.markdown(
        '<div class="fg-card" style="padding:14px 18px;margin-bottom:14px">'
        '<span style="color:var(--muted);font-size:.85rem">Le <b>score de risque</b> (0-100) est un indice relatif '
        'au canal, calibré sur la distribution de référence. Il ne doit pas être interprété comme une '
        'probabilité de fraude.</span></div>', unsafe_allow_html=True,
    )
    channel = st.segmented_control(
        "Canal de paiement", list(ml.CHANNELS),
        format_func=lambda c: ml.CHANNELS[c]["label"], default="card_banking",
        key="detect_channel",
    ) or "card_banking"
    st.caption(ml.CHANNELS[channel]["description"])
    if channel == "card_banking":
        _form_card(ctx)
    elif channel == "mobile_money":
        _form_mobile(ctx)
    else:
        _form_ecommerce(ctx)
