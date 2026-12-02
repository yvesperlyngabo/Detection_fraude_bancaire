"""Page Entraînement ML : comparaison des modèles et synthèse multi-sources."""
import glob
import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.css import render_hero

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "artifacts")
TRANSPARENT = "rgba(0,0,0,0)"


def _synthese_toutes_sources():
    lignes = []
    for chemin in sorted(glob.glob(os.path.join(ARTIFACTS_DIR, "*.json"))):
        with open(chemin, encoding="utf-8") as f:
            d = json.load(f)
        m = d["metriques_test"]
        lignes.append({
            "Source": d["source"],
            "Modèle": d["model_nom"],
            "AUC-PR": m["auc_pr"],
            "Rappel": m["rappel"],
            "Précision": m["precision"],
            "F1": m["f1"],
            "Seuil F1": d["best_threshold_f1"],
            "Test (lignes)": m["n"],
        })
    return pd.DataFrame(lignes)


def render(source: str, artefact: dict):
    render_hero(
        "🧠", "Modélisation", "Entraînement & comparaison",
        "Modèles candidats évalués sur la validation, puis performances du modèle retenu sur le test.",
    )

    m = artefact["metriques_test"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modèle retenu", artefact["model_nom"])
    c2.metric("AUC-PR (test)", f"{m['auc_pr']:.3f}")
    c3.metric("Rappel Fraude", f"{m['rappel'] * 100:.1f} %")
    c4.metric("Précision", f"{m['precision'] * 100:.1f} %")

    st.caption(artefact["protocole"])

    st.subheader("Comparaison des modèles candidats (validation)")
    comp = pd.DataFrame(artefact["comparaison_modeles"]).set_index("Modèle")
    st.dataframe(comp.style.format("{:.3f}").highlight_max(axis=0, color="#1f4d33"), width="stretch")
    fig = px.bar(comp.reset_index(), x="Modèle", y="AUC-PR val", template="plotly_dark",
                 color_discrete_sequence=["#E8B54D"],
                 title="AUC-PR de validation par modèle")
    fig.update_layout(paper_bgcolor=TRANSPARENT, plot_bgcolor=TRANSPARENT)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Synthèse des trois sources")
    synthese = _synthese_toutes_sources()
    if not synthese.empty:
        st.dataframe(synthese.style.format({
            "AUC-PR": "{:.3f}", "Rappel": "{:.3f}", "Précision": "{:.3f}",
            "F1": "{:.3f}", "Seuil F1": "{:.4f}", "Test (lignes)": "{:,}",
        }), hide_index=True, width="stretch")
    st.caption(
        "Rappel méthodologique : les splits sont temporels et les seuils sont calibrés sur la "
        "validation, jamais sur le test. PaySim est volontairement privé des variables de soldes."
    )
