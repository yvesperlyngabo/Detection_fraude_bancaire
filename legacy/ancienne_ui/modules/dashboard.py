"""Page Dashboard : vue synthétique de la source sélectionnée et du modèle associé."""
import pandas as pd
import streamlit as st

from utils.css import render_hero


def _taux_fraude(df: pd.DataFrame, colonne: str) -> float:
    if colonne not in df.columns:
        return float("nan")
    return float(df[colonne].mean())


def render(source: str, df: pd.DataFrame, artefact: dict):
    libelle = artefact["source_libelle"]
    render_hero(
        "🏠", "Vue d'ensemble", libelle,
        "Indicateurs de la source et performances du modèle sur des transactions jamais vues à l'entraînement.",
    )

    m = artefact["metriques_test"]
    prevalence = m["fraudes"] / m["n"] if m["n"] else 0.0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modèle retenu", artefact["model_nom"], help="Sélectionné sur l'AUC-PR de validation.")
    c2.metric("AUC-PR (test)", f"{m['auc_pr']:.3f}", delta=f"hasard : {prevalence:.4f}", delta_color="off",
              help="Qualité du classement par risque. La ligne de hasard vaut la prévalence de fraude.")
    c3.metric("Rappel Fraude", f"{m['rappel'] * 100:.1f} %", delta=f"{m['fraudes']} fraudes dans le test",
              delta_color="off", help="Part des fraudes réellement signalées au seuil F1 calibré.")
    c4.metric("Précision des alertes", f"{m['precision'] * 100:.1f} %",
              delta=f"{m['alertes']} alertes levées", delta_color="off",
              help="Part des alertes qui correspondent à une vraie fraude.")

    col1, col2 = st.columns([1.4, 1])
    with col1:
        st.subheader("Protocole d'évaluation")
        st.info(artefact["protocole"])
        st.caption(
            f"**{m['n']:,}** transactions test — **{m['fraudes']:,}** fraudes — "
            f"seuil F1 = **{artefact['best_threshold_f1']:.4f}** "
            f"(seuil F2, plus permissif : {artefact['best_threshold_f2']:.4f})."
            .replace(",", " ")
        )
        details = artefact.get("details_source", {})
        if details:
            st.json(details)

    with col2:
        st.subheader("Aperçu des données brutes")
        colonne_cible = {"card_banking": "Class", "ecommerce": "is_fraud", "mobile_money": "isFraud"}[source]
        if colonne_cible in df.columns:
            taux = _taux_fraude(df, colonne_cible)
            st.metric("Taux de fraude (échantillon)", f"{taux * 100:.2f} %")
        st.dataframe(df.head(8), hide_index=True, width="stretch")
        st.caption(f"Échantillon de {len(df):,} lignes affiché à titre d'illustration.".replace(",", " "))
