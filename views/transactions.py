"""Page Transactions : supervision, filtres, import et analyse détaillée."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import db, ml, services
from model import sources
from ui import details, theme

RISK_ICONS = {"LOW": "🟢", "MEDIUM": "🔵", "HIGH": "🟠", "CRITICAL": "🔴"}
DECISION_ICONS = {"ACCEPT": "✅", "REVIEW": "🟠", "BLOCK": "⛔"}


def _display(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "ID": df["external_id"],
        "Canal": df["channel"].map({c: ml.CHANNELS[c]["label"] for c in ml.CHANNELS}),
        "Montant": df["amount"].map(lambda v: f"{v:,.2f} $"),
        "Score": df["score"].round(0).astype(int),
        "Risque": df["risk_level"].map(lambda v: f"{RISK_ICONS.get(v,'')} {v}"),
        "Décision": df["decision"].map(lambda v: f"{DECISION_ICONS.get(v,'')} {v}"),
        "Date": df["occurred_at"],
    })
    return out


def _filters(ctx: dict) -> pd.DataFrame:
    with st.expander("Filtres avancés", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        channel = c1.selectbox(
            "Canal", ["Tous"] + list(ml.CHANNELS),
            format_func=lambda c: "Tous les canaux" if c == "Tous" else ml.CHANNELS[c]["label"],
            key="tx_channel",
        )
        risk = c2.multiselect("Niveau de risque", ml.RISK_ORDER, default=ml.RISK_ORDER, key="tx_risk")
        decision = c3.multiselect("Décision", ["ACCEPT", "REVIEW", "BLOCK"],
                                  default=["ACCEPT", "REVIEW", "BLOCK"], key="tx_decision")
        c4.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
        amounts = db.query_df("SELECT MIN(amount) AS lo, MAX(amount) AS hi FROM transactions")
        lo, hi = float(amounts["lo"].iloc[0] or 0), float(amounts["hi"].iloc[0] or 1)
        amin, amax = st.slider("Montant ($)", lo, hi, (lo, hi), key="tx_amount")
    return services.transactions_df(
        period_days=ctx["period"], channel=channel, risk=risk or None,
        decision=decision or None, search=ctx.get("search", ""),
        min_amount=amin, max_amount=amax,
    )


def _import_tab(ctx: dict) -> None:
    theme.section("Importer un fichier de transactions", "Validation et détection d'anomalies")
    c1, c2 = st.columns([1, 2])
    channel = c1.selectbox(
        "Canal du fichier", list(ml.CHANNELS),
        format_func=lambda c: ml.CHANNELS[c]["label"], key="import_channel",
    )
    required = ml.CHANNELS[channel]["required"]
    c2.caption("Colonnes requises : " + ", ".join(required))

    fichier = st.file_uploader("Fichier CSV", type=["csv"], key="import_file")
    if fichier is None:
        theme.empty("Déposez un CSV pour lancer la validation.")
        return
    try:
        raw = pd.read_csv(fichier)
    except Exception as exc:
        st.error(f"Lecture impossible : {exc}")
        return

    anomalies = []
    missing = [c for c in required if c not in raw.columns]
    if missing:
        anomalies.append(f"{len(missing)} colonne(s) manquante(s) : {', '.join(missing[:6])}")
    amount_col = ml.CHANNELS[channel]["amount_col"]
    if amount_col in raw.columns:
        amounts = pd.to_numeric(raw[amount_col], errors="coerce")
        neg = int((amounts < 0).sum())
        if neg:
            anomalies.append(f"{neg} montant(s) négatif(s)")
        if amounts.isna().any():
            anomalies.append(f"{int(amounts.isna().sum())} montant(s) non numérique(s)")
    dup = int(raw.duplicated().sum())
    if dup:
        anomalies.append(f"{dup} doublon(s) exact(s)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes", len(raw))
    c2.metric("Colonnes", raw.shape[1])
    c3.metric("Valeurs manquantes", int(raw.isna().sum().sum()))
    c4.metric("Anomalies détectées", len(anomalies))
    if anomalies:
        st.warning("Anomalies : " + " · ".join(anomalies))
    if missing:
        st.stop()

    st.dataframe(raw.head(15), width="stretch", hide_index=True)

    if st.button("Analyser et préparer l'import", type="primary", key="analyze_import"):
        sample = raw.head(500).reset_index(drop=True)
        try:
            feats = sources.preparer_lignes(channel, sample, ml.load_artifact(channel).get("etat"))
            scored = ml.score_prepared(channel, feats)
        except Exception as exc:
            st.error(f"Scoring impossible : {exc}")
            return
        result = raw.head(500).copy()
        result["Score"] = scored["score"].round(0).astype(int)
        result["Risque"] = scored["risk_level"]
        result["Décision"] = scored["decision"]
        st.session_state["import_prepared"] = {
            "channel": channel, "raw": sample, "features": feats, "scored": scored,
            "truncated": len(raw) > len(sample),
        }
        st.success(f"{len(sample)} ligne(s) prêtes à être importées.")
        st.dataframe(result[["Score", "Risque", "Décision"]].head(50), width="stretch")

    prepared = st.session_state.get("import_prepared")
    if prepared and prepared["channel"] == channel:
        st.caption(
            "Les lignes importées reçoivent un identifiant unique et sont scorées par le modèle actif. "
            "Les recommandations BLOCK/REVIEW génèrent automatiquement une alerte."
        )
        confirm = st.checkbox("Je confirme l'import de ces transactions", key="import_confirm")
        if st.button("Importer dans la plateforme", type="primary", disabled=not confirm,
                     key="do_import"):
            model = services.get_active_model(channel)
            if not model:
                st.error("Aucun modèle actif pour ce canal.")
                return
            sample = prepared["raw"]
            feats = prepared["features"]
            scored = prepared["scored"]
            created = 0
            for i in range(len(sample)):
                tx_id = services.insert_transaction(
                    external_id=f"TX-IMP-{db.new_id()[:8]}",
                    channel=channel,
                    amount=float(sample[ml.CHANNELS[channel]["amount_col"]].iloc[i]),
                    score=float(scored["score"].iloc[i]),
                    probability=float(scored["probability"].iloc[i]),
                    risk_level=str(scored["risk_level"].iloc[i]),
                    decision=str(scored["decision"].iloc[i]),
                    occurred_at=db.now(),
                    model=model,
                    features={k: float(v) for k, v in feats.iloc[i].to_dict().items()},
                    preview={"source": "import", "ligne": i + 1},
                )
                created += 1
                tx = services.get_transaction(tx_id)
                if tx["decision"] != "ACCEPT":
                    services.create_alert(tx, ctx["user"]["email"], ctx["user"]["role"])
            db.record_audit(ctx["user"]["email"], ctx["role"], "TRANSACTIONS_IMPORTED", channel,
                            {"count": created})
            db.notify(ctx["user"]["email"], "Import terminé",
                      f"{created} transactions importées sur {ml.CHANNELS[channel]['label']}.", "success")
            st.session_state.pop("import_prepared", None)
            st.success(f"{created} transactions importées.")
            st.rerun()


def render(ctx: dict) -> None:
    theme.page_header(
        "⇄", "Flux de paiement", "Transactions",
        "Recherchez, filtrez et analysez les transactions des trois canaux de paiement.",
    )
    tabs = st.tabs(["Supervision", "Import & validation"])
    with tabs[0]:
        df = _filters(ctx)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Transactions affichées", len(df))
        c2.metric("Score moyen", f"{df['score'].mean():.1f}" if len(df) else "—")
        c3.metric("Blocages recommandés", int((df["decision"] == "BLOCK").sum()))
        c4.metric("Montant cumulé", f"{df['amount'].sum():,.0f} $".replace(",", " ") if len(df) else "—")

        if df.empty:
            theme.empty("Aucune transaction ne correspond aux filtres.")
            return
        table = _display(df)
        event = st.dataframe(
            table, width="stretch", hide_index=True, height=430,
            on_select="rerun", selection_mode="single-row", key="tx_table",
        )
        st.caption("Sélectionnez une ligne pour ouvrir l'analyse intelligente de la transaction.")
        rows = []
        if event:
            try:
                rows = event["selection"]["rows"]
            except Exception:
                rows = []
        if rows:
            tx = services.get_transaction(df.iloc[rows[0]]["id"])
            if tx:
                theme.section("Analyse intelligente", tx["external_id"])
                details.transaction_panel(tx)
    with tabs[1]:
        _import_tab(ctx)
