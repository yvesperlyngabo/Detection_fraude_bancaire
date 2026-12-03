"""Page Prédiction : saisie manuelle ou analyse par lot (CSV) pour la source sélectionnée."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import sources
from utils.css import render_hero, render_verdict
from utils.history import ajouter_ligne_historique

CIBLE = {"card_banking": "Class", "ecommerce": "is_fraud", "mobile_money": "isFraud"}
MONTANT = {"card_banking": "Amount", "ecommerce": "amt", "mobile_money": "amount"}
REQUIS = {
    "card_banking": ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"],
    "ecommerce": ["trans_date_trans_time", "merchant", "category", "amt", "dob", "city_pop",
                  "lat", "long", "merch_lat", "merch_long", "unix_time"],
    "mobile_money": ["step", "type", "amount"],
}


def _proba_fraude(artefact: dict, X: pd.DataFrame) -> np.ndarray:
    X = X.reindex(columns=artefact["feature_columns"], fill_value=0)
    p = artefact["model"].predict_proba(X.to_numpy(np.float32))
    classes = list(artefact["model"].classes_)
    return p[:, classes.index(1)]


def _gauge(proba: float, seuil_f1: float, seuil_f2: float):
    def lg(p):
        return float(np.log10(max(p, 1e-5)))

    f2, f1 = min(seuil_f1, seuil_f2), max(seuil_f1, seuil_f2)
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=lg(proba),
        title={"text": f"Probabilité de fraude : {proba * 100:.2f} %", "font": {"size": 15}},
        gauge={
            "axis": {"range": [-5, 0], "tickvals": [-5, -4, -3, -2, -1, 0],
                     "ticktext": ["0,001 %", "0,01 %", "0,1 %", "1 %", "10 %", "100 %"]},
            "bar": {"color": "#E8B54D"},
            "bgcolor": "rgba(0,0,0,0)",
            "steps": [
                {"range": [-5, lg(f2)], "color": "rgba(52,211,153,0.35)"},
                {"range": [lg(f2), lg(f1)], "color": "rgba(245,165,36,0.35)"},
                {"range": [lg(f1), 0], "color": "rgba(251,69,112,0.35)"},
            ],
            "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.85, "value": lg(f1)},
        },
    ))
    fig.update_layout(height=270, margin=dict(l=30, r=30, t=60, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": "#E8ECF6"})
    st.plotly_chart(fig, width="stretch")


def _formulaire_card(artefact: dict):
    c1, c2 = st.columns(2)
    montant = c1.number_input("Montant", min_value=0.0, value=100.0, step=10.0)
    heure = c2.slider("Heure de la transaction", 0, 23, 12)
    texte = st.text_area(
        "Composantes V1 à V28 (séparées par des virgules)",
        value=", ".join(["0"] * 28),
        help="Ces composantes sont issues d'une ACP : en pratique, elles viennent du système bancaire.",
    )
    valeurs = [float(x.strip()) for x in texte.split(",") if x.strip() != ""]
    if len(valeurs) != 28:
        st.error("Il faut exactement 28 valeurs pour V1…V28.")
        return None
    ligne = {"Time": heure * 3600, "Amount": montant}
    ligne.update({f"V{i}": valeurs[i - 1] for i in range(1, 29)})
    return pd.DataFrame([ligne])


def _formulaire_ecommerce(artefact: dict):
    c1, c2 = st.columns(2)
    montant = c1.number_input("Montant de la transaction", min_value=0.0, value=50.0, step=5.0)
    date_tx = c2.date_input("Date")
    heure_tx = c2.time_input("Heure")
    c3, c4 = st.columns(2)
    categories = artefact["etat"].get("categories", [])
    marchands = artefact["etat"].get("marchands", [])
    categorie = c3.selectbox("Catégorie", categories)
    marchand = c4.selectbox("Marchand", marchands + ["Autre"])
    c5, c6, c7 = st.columns(3)
    age = c5.number_input("Âge du client", 18, 100, 40)
    distance = c6.number_input("Distance client-marchand (km)", 0.0, 10000.0, 10.0, step=5.0)
    population = c7.number_input("Population de la ville", 0, 10_000_000, 50_000, step=10_000)

    date_complete = pd.Timestamp.combine(date_tx, heure_tx)
    # Base temporelle cohérente avec le fichier (décalage observé dans le jeu Kaggle).
    unix = int((date_complete - pd.Timestamp("2019-01-01")).total_seconds()) + 1_325_376_000
    ligne = {
        "trans_date_trans_time": date_complete.strftime("%Y-%m-%d %H:%M:%S"),
        "merchant": marchand,
        "category": categorie,
        "amt": montant,
        "dob": (date_complete - pd.Timedelta(days=age * 365.25)).strftime("%Y-%m-%d"),
        "city_pop": population,
        "lat": 0.0,
        "long": 0.0,
        "merch_lat": 0.0,
        # 1 degré de latitude ≈ 111,32 km : suffisant pour retrouver la distance demandée.
        "merch_long": distance / 111.32,
        "unix_time": unix,
    }
    return pd.DataFrame([ligne])


def _formulaire_mobile(artefact: dict):
    c1, c2, c3 = st.columns(3)
    montant = c1.number_input("Montant", min_value=0.0, value=10_000.0, step=1_000.0)
    step = c2.number_input("Pas de temps (heure depuis le début)", 1, 743, 100)
    type_tx = c3.selectbox("Type d'opération", artefact["etat"].get("types", ["TRANSFER", "CASH_OUT"]))
    return pd.DataFrame([{"step": step, "type": type_tx, "amount": montant}])


def _afficher_resultat(source: str, artefact: dict, df_ligne: pd.DataFrame, seuil: float):
    X = sources.preparer_lignes(source, df_ligne, artefact.get("etat"))
    proba = float(_proba_fraude(artefact, X)[0])
    statut = "Fraude" if proba >= seuil else "Normal"
    render_verdict(statut, proba, seuil)

    niveau = "Élevé" if proba >= artefact["best_threshold_f1"] else (
        "Moyen" if proba >= artefact["best_threshold_f2"] else "Faible"
    )
    pastille = {"Élevé": "🔴", "Moyen": "🟠", "Faible": "🟢"}[niveau]
    st.markdown(f"**Niveau de risque : {pastille} {niveau}**")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.metric("Probabilité de fraude", f"{proba * 100:.2f} %")
        st.metric("Seuil utilisé", f"{seuil:.4f}")
    with col2:
        _gauge(proba, artefact["best_threshold_f1"], artefact["best_threshold_f2"])

    if hasattr(artefact["model"], "feature_importances_"):
        imp = pd.Series(artefact["model"].feature_importances_, index=artefact["feature_columns"])
        top = imp.sort_values(ascending=False).head(10)[::-1]
        fig = px.bar(x=top.values, y=top.index, orientation="h", template="plotly_dark",
                     labels={"x": "Importance", "y": ""}, title="Variables les plus importantes du modèle")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=340)
        st.plotly_chart(fig, width="stretch")
    return proba, statut


def render(source: str, artefact: dict, history_path: str):
    render_hero(
        "🔮", "Analyse instantanée", "Prédiction",
        "Saisissez une transaction ou importez un CSV au schéma de la source sélectionnée.",
    )
    seuil = st.slider("Seuil de décision", 0.0, 1.0, float(round(artefact["best_threshold_f1"], 4)), 0.001)
    mode = st.radio("Mode d'analyse", ["Saisie manuelle", "Fichier CSV"], horizontal=True)

    if mode == "Saisie manuelle":
        if source == "card_banking":
            df_ligne = _formulaire_card(artefact)
        elif source == "ecommerce":
            df_ligne = _formulaire_ecommerce(artefact)
        else:
            df_ligne = _formulaire_mobile(artefact)

        if df_ligne is None:
            return
        if st.button("🔍 Analyser la transaction", type="primary"):
            proba, statut = _afficher_resultat(source, artefact, df_ligne, seuil)
            ligne = {
                "Horodatage": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Source": artefact["source_libelle"],
                "Montant": float(df_ligne[MONTANT[source]].iloc[0]),
                "Seuil utilisé": seuil,
                "Statut prédit": statut,
                "Probabilité Fraude (%)": round(proba * 100, 3),
            }
            ajouter_ligne_historique(ligne, history_path)
            st.caption("✅ Analyse ajoutée à l'historique.")

    else:
        fichier = st.file_uploader("CSV brut de la source", type=["csv"])
        if fichier is None:
            st.info("Colonnes attendues : " + ", ".join(REQUIS[source]))
            return
        try:
            df = pd.read_csv(fichier, sep=None, engine="python")
        except Exception as exc:
            st.error(f"Lecture impossible : {exc}")
            return
        manquantes = [c for c in REQUIS[source] if c not in df.columns]
        if manquantes:
            st.error("Colonnes manquantes : " + ", ".join(manquantes))
            return
        if st.button("🔍 Analyser le fichier", type="primary"):
            X = sources.preparer_lignes(source, df, artefact.get("etat"))
            probas = _proba_fraude(artefact, X)
            resultat = df.copy()
            resultat["Probabilité Fraude (%)"] = np.round(probas * 100, 3)
            resultat["Statut prédit"] = np.where(probas >= seuil, "Fraude", "Normal")
            st.dataframe(resultat.head(200), hide_index=True, width="stretch")
            st.download_button(
                "⬇️ Télécharger les résultats",
                data=resultat.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"predictions_{source}.csv",
                mime="text/csv",
            )
