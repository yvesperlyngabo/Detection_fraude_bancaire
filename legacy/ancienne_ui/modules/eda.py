"""Page Exploration : distributions et corrélations sur un échantillon de la source."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.css import render_hero

CIBLE = {"card_banking": "Class", "ecommerce": "is_fraud", "mobile_money": "isFraud"}
MONTANT = {"card_banking": "Amount", "ecommerce": "amt", "mobile_money": "amount"}


def render(source: str, df: pd.DataFrame):
    render_hero("📊", "Exploration", "Analyse descriptive", "Répartition de la cible, montants et corrélations.")

    ycol, mcol = CIBLE[source], MONTANT[source]
    if ycol not in df.columns or mcol not in df.columns:
        st.error("Colonnes cible/montant introuvables dans l'échantillon.")
        return

    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Répartition de la cible")
        comptes = df[ycol].value_counts().rename_axis("Classe").reset_index(name="Nombre")
        comptes["Classe"] = comptes["Classe"].map({0: "Non-Fraude", 1: "Fraude"}).fillna(comptes["Classe"])
        fig = px.pie(comptes, values="Nombre", names="Classe", template="plotly_dark",
                     color="Classe", color_discrete_map={"Non-Fraude": "#34D399", "Fraude": "#FB4570"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    with c2:
        st.subheader("Distribution des montants")
        tmp = df[[mcol, ycol]].copy()
        tmp["Classe"] = tmp[ycol].map({0: "Non-Fraude", 1: "Fraude"})
        tmp["Montant log"] = np.log1p(tmp[mcol].clip(lower=0))
        fig = px.histogram(tmp, x="Montant log", color="Classe", barmode="overlay", opacity=0.65,
                           template="plotly_dark", nbins=60,
                           color_discrete_map={"Non-Fraude": "#34D399", "Fraude": "#FB4570"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Statistiques descriptives")
    numeriques = df.select_dtypes(include=["number"]).drop(columns=[ycol], errors="ignore")
    st.dataframe(numeriques.describe().T.round(3), width="stretch")

    if numeriques.shape[1] >= 2:
        st.subheader("Corrélations (échantillon)")
        corr = numeriques.corr(numeric_only=True)
        cols = list(corr.columns[:12])
        fig = px.imshow(corr.loc[cols, cols], text_auto=".2f", template="plotly_dark",
                        color_continuous_scale="RdBu", zmin=-1, zmax=1)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=520)
        st.plotly_chart(fig, width="stretch")
