"""Page 1 : Dashboard — performances honnêtes du modèle, file d'alertes et synthèse des données."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from preprocessing import encoder_features, nettoyer_et_enrichir
from utils.css import COULEURS_TARGET, render_hero

TRANSPARENT = "rgba(0,0,0,0)"


def _niveau(score: float, seuil_f1: float, seuil_f2: float) -> str:
    """Niveau de risque : Élevé au-dessus du seuil F1, Moyen au-dessus du seuil F2 (rappel privilégié)."""
    if score >= seuil_f1:
        return "Élevé"
    if score >= seuil_f2:
        return "Moyen"
    return "Faible"


@st.cache_data(show_spinner=False)
def _scorer_clients_test(df: pd.DataFrame, _artefacts: dict, cle_modele: tuple):
    """Score de risque des transactions des clients mis de côté à l'entraînement (jamais vus par le modèle).
    `cle_modele` ne sert qu'à invalider le cache lorsque le modèle change."""
    clients_test = _artefacts.get("clients_test")
    if not clients_test or "ID Clients" not in df.columns:
        return None
    df_clean, _ = nettoyer_et_enrichir(df, top_localisations=_artefacts["top_localisations"])
    X, _ = encoder_features(df_clean, feature_columns=_artefacts["feature_columns"])
    masque = df_clean["ID Clients"].astype(str).isin(clients_test).to_numpy()
    if not masque.any():
        return None
    sous = df_clean.loc[masque].copy()
    proba = _artefacts["model"].predict_proba(_artefacts["scaler"].transform(X[masque]))
    idx_fraude = list(_artefacts["label_encoder"].classes_).index("Fraude")
    sous["Score de risque"] = proba[:, idx_fraude]
    return sous


def _bloc_performances(artefacts: dict):
    """Cartes de performance sur clients jamais vus (jeu de test de l'entraînement)."""
    m = (artefacts.get("metriques_fraude_test") or {}).get("seuil_f1")
    n_test = artefacts.get("metriques_test", {}).get("n_test")
    if not m or not n_test:
        st.info("Ce modèle a été entraîné avec une ancienne version : relancez l'entraînement pour afficher "
                "les performances mesurées sur des clients jamais vus.")
        return None

    retrouvees = round(m["rappel"] * m["n_fraudes"])
    prevalence = m["n_fraudes"] / n_test
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC-PR (clients jamais vus)", f"{m['auc_pr']:.2f}",
              delta=f"hasard : {prevalence:.2f}", delta_color="off",
              help="Qualité du classement des transactions par risque. Un classement au hasard donne "
                   "environ la proportion de fraudes.")
    c2.metric("Fraudes retrouvées", f"{m['rappel'] * 100:.0f} %",
              delta=f"{retrouvees} sur {m['n_fraudes']}", delta_color="off",
              help="Rappel : part des fraudes du jeu de test signalées par une alerte.")
    c3.metric("Précision des alertes", f"{m['precision'] * 100:.0f} %",
              delta=f"{m['n_alertes']} alertes levées", delta_color="off",
              help="Part des alertes qui sont de vraies fraudes.")
    c4.metric("Seuil de décision", f"{m['seuil']:.3f}",
              help="Une transaction dont la probabilité de fraude dépasse ce seuil déclenche une alerte.")
    st.caption(
        f"Mesuré sur {n_test} transactions de clients mis de côté avant tout choix du modèle "
        f"({artefacts.get('model_nom', 'modèle')}). Cet outil priorise les alertes à traiter : "
        "il ne remplace pas une décision humaine."
    )
    return m, retrouvees, n_test


def _entonnoir(m: dict, retrouvees: int, n_test: int):
    fig = go.Figure(go.Funnel(
        y=["Transactions analysées", "Alertes levées", "Fraudes retrouvées"],
        x=[n_test, m["n_alertes"], retrouvees],
        textinfo="value",
        marker={"color": ["#3A4A6E", "#E8B54D", "#FB4570"]},
    ))
    fig.update_layout(template="plotly_dark", paper_bgcolor=TRANSPARENT, plot_bgcolor=TRANSPARENT,
                      margin={"l": 10, "r": 10, "t": 10, "b": 10}, height=260)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Parmi {m['n_fraudes']} fraudes du jeu de test, {retrouvees} sont retrouvées.")


def _file_alertes(df_raw: pd.DataFrame, artefacts: dict, n_lignes: int = 10):
    seuil_f1 = artefacts.get("best_threshold_f1", 0.5)
    seuil_f2 = artefacts.get("best_threshold_f2", seuil_f1)
    cle = (artefacts.get("model_nom"), round(float(seuil_f1), 6))
    sous = _scorer_clients_test(df_raw, artefacts, cle)
    if sous is None:
        st.info("La file d'alertes s'affiche pour les clients de test du jeu de données par défaut ; "
                "elle est indisponible pour le jeu actif.")
        return

    top = sous.sort_values("Score de risque", ascending=False).head(n_lignes).copy()
    top["Niveau"] = [_niveau(s, seuil_f1, seuil_f2) for s in top["Score de risque"]]
    colonnes = ["Score de risque", "Niveau", "ID Clients", "Type de transaction", "Localisation",
                "Montant", "Date", "Target"]
    top = top[[c for c in colonnes if c in top.columns]].rename(columns={"Target": "Étiquette du jeu de données"})
    st.dataframe(
        top, hide_index=True, width="stretch",
        column_config={
            "Score de risque": st.column_config.ProgressColumn(
                "Score de risque", min_value=0.0, max_value=1.0, format="%.2f"),
            "Montant": st.column_config.NumberColumn("Montant (FCFA)", format="%.0f"),
            "Date": st.column_config.DatetimeColumn("Date", format="YYYY-MM-DD HH:mm"),
        },
    )
    st.caption(
        f"Niveaux : Élevé = score ≥ {seuil_f1:.3f} (seuil F1), Moyen = score ≥ {seuil_f2:.3f} "
        "(seuil privilégiant le rappel), Faible sinon. La colonne « Étiquette du jeu de données » sert "
        "à vérifier les alertes ; elle n'est pas connue en production."
    )


def _tendance_hebdomadaire(df_raw: pd.DataFrame):
    df_t = df_raw.copy()
    df_t["Date"] = pd.to_datetime(df_t["Date"], errors="coerce")
    df_t = df_t.dropna(subset=["Date"])
    df_t["Semaine"] = df_t["Date"].dt.to_period("W").dt.start_time
    tendance = df_t.groupby(["Semaine", "Target"]).size().reset_index(name="Nombre")
    fig = px.area(
        tendance, x="Semaine", y="Nombre", color="Target",
        color_discrete_map=COULEURS_TARGET,
        category_orders={"Target": ["Normal", "Suspect", "Fraude"]},
        template="plotly_dark",
    )
    fig.update_layout(
        paper_bgcolor=TRANSPARENT, plot_bgcolor=TRANSPARENT, height=320,
        legend={"orientation": "h", "y": 1.12, "x": 0, "title": None},
        yaxis_title="Transactions par semaine", xaxis_title=None,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
    )
    st.plotly_chart(fig, width="stretch")


def render(df_raw: pd.DataFrame, artefacts: dict | None, model):
    render_hero(
        "🏦", "Vue d'ensemble", "Détection de la fraude financière",
        "Priorisez les transactions à risque, évaluez le modèle et testez une classification en temps réel.",
    )

    # ---- Performances honnêtes du modèle ----
    if artefacts:
        st.subheader("Performance du modèle")
        resultat = _bloc_performances(artefacts)
    else:
        st.warning("Aucun modèle entraîné : lancez l'entraînement pour afficher les performances.")
        resultat = None

    if resultat:
        m, retrouvees, n_test = resultat
        col1, col2 = st.columns([1, 1.4])
        with col1:
            st.subheader("Entonnoir de détection")
            _entonnoir(m, retrouvees, n_test)
        with col2:
            st.subheader("File d'alertes prioritaires")
            _file_alertes(df_raw, artefacts)

    st.markdown("---")

    # ---- Synthèse des données ----
    st.subheader("Jeu de données")
    n_fraudes = int((df_raw["Target"] == "Fraude").sum())
    clients_uniques = df_raw["ID Clients"].nunique() if "ID Clients" in df_raw.columns else None
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions", f"{df_raw.shape[0]:,}".replace(",", " "))
    col2.metric("Fraudes recensées", n_fraudes, delta=f"{n_fraudes / len(df_raw) * 100:.1f} % des transactions",
                delta_color="off")
    if clients_uniques is not None:
        col3.metric("Clients uniques", f"{clients_uniques:,}".replace(",", " "))
    col4.metric("Montant total", f"{df_raw['Montant'].sum():,.0f} FCFA".replace(",", " "))

    if "Date" in df_raw.columns:
        col1, col2 = st.columns([1.6, 1])
        with col1:
            st.subheader("Activité hebdomadaire")
            _tendance_hebdomadaire(df_raw)
        with col2:
            st.subheader("Répartition globale")
            counts = df_raw["Target"].value_counts().reindex(["Normal", "Suspect", "Fraude"])
            fig = px.pie(values=counts.values, names=counts.index, color=counts.index,
                         color_discrete_map=COULEURS_TARGET, hole=0.55, template="plotly_dark")
            fig.update_layout(paper_bgcolor=TRANSPARENT, showlegend=True, height=320,
                              margin={"l": 10, "r": 10, "t": 30, "b": 10})
            st.plotly_chart(fig, width="stretch")

    with st.expander("Comment lire ces chiffres"):
        st.markdown(
            """
            - La variable cible **`Target`** a trois classes : 🟢 **Normal**, 🟠 **Suspect** (à surveiller),
              🔴 **Fraude** (fraude avérée dans le jeu de données).
            - Les performances sont mesurées sur des **clients jamais vus** par le modèle : c'est la situation
              d'un nouveau client, et la mesure la plus honnête.
            - L'**AUC-PR** résume la qualité du classement par risque ; le **hasard** vaut la proportion de fraudes.
            - Le **seuil de décision** arbitre entre fraudes manquées et fausses alertes : l'abaisser retrouve plus
              de fraudes mais lève plus d'alertes.
            """
        )
