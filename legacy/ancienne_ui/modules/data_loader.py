"""Page Import & données : description de la source brute et diagnostic qualité."""
import pandas as pd
import streamlit as st

from utils.css import render_hero


def render(source: str, df, artefact: dict):
    render_hero(
        "📂", "Données sources", artefact["source_libelle"],
        "Schéma brut, aperçu et qualité du fichier utilisé pour l'entraînement.",
    )

    st.subheader("Protocole et prétraitement")
    st.info(artefact["protocole"])
    st.caption(
        "Les transformations sont définies dans `model/sources.py` et réutilisées à l'identique "
        "pour l'entraînement et la prédiction. Les splits sont temporels."
    )

    st.subheader("Qualité de l'échantillon")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes", f"{len(df):,}".replace(",", " "))
    c2.metric("Colonnes", df.shape[1])
    c3.metric("Valeurs manquantes", int(df.isna().sum().sum()))
    c4.metric("Doublons", int(df.duplicated().sum()))

    with st.expander("Schéma (types)"):
        schema = pd.DataFrame({
            "Colonne": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Non nulles": [int(v) for v in df.notna().sum()],
        })
        st.dataframe(schema, hide_index=True, width="stretch")

    st.subheader("Aperçu")
    st.dataframe(df, hide_index=True, width="stretch")

    if source == "mobile_money":
        st.warning(
            "Colonnes exclues volontairement : `isFlaggedFraud` (fuite de label) et les soldes "
            "(cohérence arithmétique propre à la simulation, scores quasi parfaits mais non transposables)."
        )
    elif source == "ecommerce":
        st.warning(
            "Colonnes personnelles exclues : nom, prénom, adresse, numéro de carte (utilisé uniquement "
            "comme identifiant haché pour les variables de vélocité), date de naissance (transformée en âge)."
        )
