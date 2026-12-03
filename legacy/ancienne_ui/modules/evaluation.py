"""Page Évaluation : courbes, matrice de confusion et seuil de décision."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils.css import render_hero


def render(artefact: dict):
    render_hero(
        "📉", "Évaluation approfondie", "Performance détaillée & seuil",
        "Courbes précision-rappel / ROC et matrice de confusion sur un échantillon du test.",
    )

    y = np.asarray(artefact["eval_y"]).astype(int)
    proba = np.asarray(artefact["eval_proba"]).astype(float)
    seuil_defaut = float(artefact["best_threshold_f1"])

    m = artefact["metriques_test"]
    st.caption(
        f"Test complet : {m['n']:,} transactions, {m['fraudes']:,} fraudes. "
        f"Les courbes ci-dessous utilisent un échantillon de {len(y):,} lignes. "
        f"Seuil F1 calibré : {seuil_defaut:.4f}."
        .replace(",", " ")
    )

    seuil = st.slider("Seuil de décision (probabilité de fraude)", 0.0, 1.0, float(round(seuil_defaut, 3)), 0.005)
    pred = (proba >= seuil).astype(int)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Précision", f"{precision_score(y, pred, zero_division=0) * 100:.1f} %")
    c2.metric("Rappel", f"{recall_score(y, pred, zero_division=0) * 100:.1f} %")
    c3.metric("F1", f"{f1_score(y, pred, zero_division=0) * 100:.1f} %")
    c4.metric("Fraudes manquées", int(((pred == 0) & (y == 1)).sum()))
    c5.metric("Fausses alertes", int(((pred == 1) & (y == 0)).sum()))

    col1, col2, col3 = st.columns(3)
    with col1:
        p, r, _ = precision_recall_curve(y, proba)
        fig = go.Figure(go.Scatter(x=r, y=p, mode="lines", line=dict(color="#FB4570"), name="P-R"))
        fig.update_layout(title=f"Précision-rappel (AUC-PR={average_precision_score(y, proba):.3f})",
                          xaxis_title="Rappel", yaxis_title="Précision", template="plotly_dark",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    with col2:
        fpr, tpr, _ = roc_curve(y, proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color="#2DD4BF"),
                                 name=f"ROC (AUC={roc_auc_score(y, proba):.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="gray", dash="dash"),
                                 name="Hasard"))
        fig.update_layout(title="Courbe ROC", xaxis_title="Faux positifs", yaxis_title="Vrais positifs",
                          template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    with col3:
        cm = confusion_matrix(y, pred)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", template="plotly_dark",
                        x=["Non-Fraude", "Fraude"], y=["Non-Fraude", "Fraude"],
                        labels={"x": "Prédiction", "y": "Réalité", "color": "Nombre"},
                        title=f"Matrice de confusion (seuil {seuil:.3f})")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Rapport de classification (test complet, seuil F1)")
    rapport = artefact["rapport_test"]
    st.dataframe(pd.DataFrame(rapport).T.round(3), width="stretch")
