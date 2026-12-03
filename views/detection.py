"""Page Détection des fraudes : scoring manuel d'une transaction."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import auth, db, ml, services
from model import sources
from ui import theme


def _signals(signals: list[dict]) -> None:
    if not signals:
        theme.empty(theme.t("detection.no_signal"))
        return
    for s in signals:
        st.markdown(f"""
        <div class="fg-signal">
          <span class="nm">{s['signal']}</span>
          <div style="width:140px;background:var(--surface2);border-radius:3px">
            <div class="bar" style="width:{max(6, s['impact'])}%"></div>
          </div>
          <span class="vl">{s['impact']:.0f}%</span>
        </div>""", unsafe_allow_html=True)


def _shap_chart(payload: dict) -> None:
    contributions = list(reversed(payload["contributions"]))
    valeurs = [c["contribution"] for c in contributions]
    labels = [c["signal"] for c in contributions]
    couleurs = [
        ml.RISK_COLORS["CRITICAL"] if v > 0 else ml.RISK_COLORS["LOW"] for v in valeurs
    ]
    fig = go.Figure(go.Bar(
        x=valeurs, y=labels, orientation="h",
        marker_color=couleurs,
        text=[f"{v:+.3f}" for v in valeurs], textposition="outside",
        hovertemplate="%{y}<br>Contribution : %{x:+.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=theme.t("detection.shap_title"),
        xaxis_title=theme.t("detection.shap_axis"),
        height=max(300, 34 * len(labels) + 90),
        margin=dict(l=10, r=30, t=44, b=10),
    )
    fig.add_vline(x=0, line_width=1, line_color="rgba(148,163,184,0.5)")
    st.plotly_chart(theme.style_fig(fig), width="stretch")


def _shap_summary(payload: dict) -> str:
    contributions = payload["contributions"]
    hausse = [c["signal"].lower() for c in contributions if c["contribution"] > 0][:3]
    baisse = [c["signal"].lower() for c in contributions if c["contribution"] < 0][:2]
    debut = (
        "Les facteurs qui augmentent le plus le risque sont : "
        + ", ".join(hausse) + "." if hausse else
        "Aucun facteur n'augmente nettement le risque."
    )
    fin = (
        " À l'inverse, " + ", ".join(baisse) + " le réduisent."
        if baisse else ""
    )
    return debut + fin + " Ces contributions expliquent la probabilité du modèle, pas une causalité métier."


def _result(channel: str, raw: pd.DataFrame, ctx: dict,
            feats: pd.DataFrame | None = None, mode: str = "manual") -> None:
    art = ml.cached_artifact(channel)
    if feats is None:
        feats = sources.preparer_lignes(channel, raw, art.get("etat"))
    scored = ml.score_prepared(channel, feats).iloc[0].to_dict()
    features = {k: float(v) for k, v in feats.iloc[0].to_dict().items()}
    probability = float(scored["probability"])
    score = float(scored["score"])
    level = ml.risk_level_from_probability(channel, probability)
    p_f1, p_f2 = ml.thresholds(channel)
    signals, _ = ml.explain(channel, features, scored["decision"])
    payload, shap_error = ml.shap_explain(channel, features, top_n=8)
    explanation = ml.build_explanation(
        channel,
        payload["contributions"] if payload else signals,
        scored["decision"],
    )
    model = services.get_active_model(channel)
    mode_label = theme.t(f"detection.mode.{mode}") if mode in ("known", "new") else theme.t("detection.instant")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        st.markdown(f"""
        <div class="fg-score-hero">
          <div class="fg-kicker">{ml.CHANNELS[channel]['label']} · {mode_label}</div>
          <div class="score" style="color:{ml.RISK_COLORS[level]}">{probability * 100:.2f}<small>%</small></div>
          <div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap">
            {theme.risk_badge(level)}
            {theme.decision_badge(scored['decision'])}
          </div>
          <div style="margin-top:12px;font-size:.78rem;color:var(--muted)">
            {theme.t('detection.model')} {model['name'] if model else art['model_nom']} · {model['version'] if model else 'v1.0.0'}<br>
            {theme.t('detection.probability')} · {theme.t('detection.risk_index')} {score:.0f}/100
          </div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.plotly_chart(theme.log_gauge(probability, channel, height=240), width="stretch")
    with c3:
        st.markdown(f"""
        <div class="fg-card" style="height:100%">
          <div class="fg-kicker">{theme.t('detection.recommendation')}</div>
          <div style="font-family:'Space Grotesk';font-size:1.55rem;font-weight:700;margin:4px 0 8px 0">
            {scored['decision']}
          </div>
          <p style="font-size:.83rem;color:var(--muted);margin:0">{explanation}</p>
          <p style="font-size:.74rem;color:var(--muted);margin:10px 0 0 0">
            {theme.t('detection.threshold_rule', f1=f"{p_f1:.3f}", f2=f"{p_f2:.3f}")}
          </p>
        </div>""", unsafe_allow_html=True)

    c4, c5 = st.columns([1.15, 1])
    with c4:
        theme.section(theme.t("detection.shap_title"), theme.t("detection.shap_hint"))
        if payload:
            _shap_chart(payload)
            st.caption(_shap_summary(payload))
        else:
            message = {
                "absent": theme.t("detection.shap_absent"),
                "unsupported": theme.t("detection.shap_unsupported"),
            }.get(shap_error or "", theme.t("detection.shap_unsupported"))
            st.info(message)
            theme.section(theme.t("detection.signals"), theme.t("detection.signals_hint"))
            _signals(signals)
    with c5:
        theme.section(theme.t("detection.decision"), theme.t("detection.no_auto"))
        st.caption(theme.t("detection.no_auto_note"))
        can_alert = auth.has_perm(ctx["user"], "alerts.manage")
        if st.button(theme.t("detection.save_alert"), type="primary", key="save_detection",
                     disabled=not can_alert or scored["decision"] == "ACCEPT"):
            tx_id = services.insert_transaction(
                external_id=f"TX-SIM-{db.new_id()[:8]}",
                channel=channel,
                amount=float(raw[ml.CHANNELS[channel]["amount_col"]].iloc[0]),
                score=score,
                probability=probability,
                risk_level=level,
                decision=scored["decision"],
                occurred_at=db.now(),
                model=model or {"name": art["model_nom"], "version": "v1.0.0"},
                features=features,
                preview={"source": "saisie manuelle", "mode": mode},
            )
            tx = services.get_transaction(tx_id)
            services.create_alert(tx, ctx["user"]["email"], ctx["role"])
            db.record_audit(ctx["user"]["email"], ctx["role"], "MANUAL_SCORING", tx["external_id"],
                            {"decision": scored["decision"], "probability": probability})
            st.success(theme.t("detection.saved", id=tx["external_id"]))
        if not can_alert:
            st.caption(theme.t("common.read_only"))
        if mode == "new":
            st.caption(theme.t("detection.new_client_note"))
        elif mode == "known":
            st.caption(theme.t("detection.known_client_note"))


def _form_card(ctx: dict) -> None:
    with st.form("form_card"):
        c1, c2, c3 = st.columns(3)
        montant = c1.number_input(theme.t("detection.amount"), min_value=0.0, value=250.0,
                                  step=10.0)
        heure = c2.slider(theme.t("detection.hour"), 0, 23, 14)
        jour = c3.number_input(theme.t("detection.day"), min_value=0, value=86400, step=3600)
        with st.expander(theme.t("detection.pca")):
            texte = st.text_area(
                theme.t("detection.pca_values"),
                value=", ".join(["0"] * 28), label_visibility="collapsed",
            )
        submitted = st.form_submit_button(theme.t("detection.analyze"), type="primary")
    if not submitted:
        return
    try:
        valeurs = [float(x.strip()) for x in texte.split(",") if x.strip() != ""]
    except ValueError:
        st.error(theme.t("detection.pca_invalid"))
        return
    if len(valeurs) != 28:
        st.error(theme.t("detection.pca_count"))
        return
    ligne = {"Time": heure * 3600, "Amount": montant}
    ligne.update({f"V{i}": valeurs[i - 1] for i in range(1, 29)})
    _result("card_banking", pd.DataFrame([ligne]), ctx)


def _form_mobile(ctx: dict) -> None:
    types = ml.cached_artifact("mobile_money")["etat"].get("types") or [
        "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    with st.form("form_mobile"):
        c1, c2, c3 = st.columns(3)
        montant = c1.number_input(theme.t("detection.amount"), min_value=0.0, value=12_000.0,
                                  step=1_000.0)
        step = c2.number_input(theme.t("detection.step"), min_value=1, max_value=743, value=320)
        type_tx = c3.selectbox(theme.t("detection.operation"), types)
        submitted = st.form_submit_button(theme.t("detection.analyze"), type="primary")
    if submitted:
        _result("mobile_money",
                pd.DataFrame([{"step": step, "type": type_tx, "amount": montant}]), ctx)


def _form_ecommerce(ctx: dict) -> None:
    etat = ml.cached_artifact("ecommerce")["etat"]
    categories = etat.get("categories", [])
    marchands = etat.get("marchands", [])
    with st.form("form_ecom"):
        c1, c2, c3 = st.columns(3)
        montant = c1.number_input(theme.t("detection.amount"), min_value=0.0, value=90.0,
                                  step=5.0)
        categorie = c2.selectbox(theme.t("detection.category"), categories)
        marchand = c3.selectbox(theme.t("detection.merchant"),
                                marchands + [theme.t("detection.other")])
        c4, c5, c6, c7 = st.columns(4)
        age = c4.number_input(theme.t("detection.age"), 18, 100, 35)
        distance = c5.number_input(theme.t("detection.distance"), 0.0, 20_000.0, 15.0, step=5.0)
        population = c6.number_input(theme.t("detection.population"), 0, 10_000_000, 80_000,
                                     step=10_000)
        heure = c7.slider(theme.t("detection.hour_short"), 0, 23, 21)
        submitted = st.form_submit_button(theme.t("detection.analyze"), type="primary")
    if not submitted:
        return
    date = pd.Timestamp("2020-07-15") + pd.Timedelta(hours=int(heure))
    unix = int(date.timestamp())
    ligne = {
        "trans_date_trans_time": date.strftime("%Y-%m-%d %H:%M:%S"),
        "merchant": marchand if marchand != theme.t("detection.other")
        else "__marchand_inconnu__",
        "category": categorie,
        "amt": montant,
        "dob": (date - pd.Timedelta(days=age * 365.25)).strftime("%Y-%m-%d"),
        "city_pop": population,
        "lat": 0.0, "long": 0.0, "merch_lat": 0.0,
        "merch_long": distance / 111.32,
        "unix_time": unix,
    }
    _result("ecommerce", pd.DataFrame([ligne]), ctx)


def _form_bank(ctx: dict) -> None:
    etat = ml.cached_artifact("bank_transaction").get("etat") or {}
    types = etat.get("types") or ["ATM", "Paiement en ligne", "Paiement électronique"]
    statuts = etat.get("statuts") or ["Echoué", "En attente", "Validé"]
    localisations = etat.get("localisations") or ["Dakar"]

    mode = st.radio(
        theme.t("detection.mode"), ["known", "new"],
        format_func=lambda value: theme.t(f"detection.mode.{value}"),
        horizontal=True, key="bank_mode",
    )
    connait = mode == "known"
    client = None
    derniere = None
    if connait:
        clients = sources.clients_bank()
        client = st.selectbox(theme.t("detection.client"), clients, key="bank_client")
        derniere = sources.derniere_transaction_bank(client)
        if derniere:
            st.caption(theme.t(
                "detection.known_history",
                date=derniere["date"].strftime("%Y-%m-%d %H:%M"),
                amount=f"{derniere['montant']:,.0f}".replace(",", " "),
            ))

    date_def = derniere["date"].date() if derniere else pd.Timestamp.now().date()
    heure_def = derniere["date"].time().replace(microsecond=0) if derniere else pd.Timestamp.now().time().replace(microsecond=0)
    montant_def = float(derniere["montant"]) if derniere else 50_000.0
    index_type = types.index(derniere["type"]) if derniere and derniere["type"] in types else 0
    index_statut = statuts.index(derniere["statut"]) if derniere and derniere["statut"] in statuts else 0
    index_loc = localisations.index(derniere["localisation"]) if derniere and derniere["localisation"] in localisations else 0

    with st.form("form_bank"):
        c1, c2, c3 = st.columns(3)
        date = c1.date_input(theme.t("detection.date"), value=date_def)
        heure = c2.time_input(theme.t("detection.time"), value=heure_def)
        montant = c3.number_input(
            theme.t("detection.amount_fcfa"), min_value=0.0, value=montant_def, step=1_000.0
        )
        c4, c5, c6 = st.columns(3)
        type_tx = c4.selectbox(theme.t("detection.type"), types, index=index_type)
        statut = c5.selectbox(theme.t("detection.status"), statuts, index=index_statut)
        localisation = c6.selectbox(
            theme.t("detection.location"), localisations, index=index_loc
        )
        submitted = st.form_submit_button(theme.t("detection.analyze"), type="primary")
    if not submitted:
        return

    horodatage = pd.Timestamp.combine(date, heure)
    ligne = {
        "ID Clients": str(client) if connait else "NOUVEAU",
        "Type de transaction": type_tx,
        "Status operation": statut,
        "Localisation": localisation,
        "Date": horodatage,
        "Montant": montant,
    }
    historique = (
        {str(client): sources.contexte_historique_bank(client, horodatage)}
        if connait else None
    )
    feats = sources.preparer_bank_batch(pd.DataFrame([ligne]), etat, historique)
    _result("bank_transaction", pd.DataFrame([ligne]), ctx, feats=feats, mode=mode)


def render(ctx: dict) -> None:
    theme.page_header(
        "◎", theme.t("detection.eyebrow"), theme.t("page.detection.title"),
        theme.t("page.detection.subtitle"),
    )
    st.markdown(
        '<div class="fg-card" style="padding:14px 18px;margin-bottom:14px">'
        f'<span style="color:var(--muted);font-size:.85rem">{theme.t("detection.note")}</span>'
        '</div>', unsafe_allow_html=True,
    )
    channel = st.segmented_control(
        theme.t("detection.channel"), list(ml.CHANNELS),
        format_func=lambda c: ml.CHANNELS[c]["label"], default="card_banking",
        key="detect_channel",
    ) or "card_banking"
    st.caption(ml.CHANNELS[channel]["description"])
    if channel == "card_banking":
        _form_card(ctx)
    elif channel == "mobile_money":
        _form_mobile(ctx)
    elif channel == "ecommerce":
        _form_ecommerce(ctx)
    else:
        _form_bank(ctx)
