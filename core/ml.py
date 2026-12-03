"""Moteur ML : chargement des artefacts, scoring, niveaux de risque et explications.

L'interface affiche désormais la **probabilité de fraude** calibrée par le modèle, en
complément d'un indice de risque (0-100) qui reste un rang percentile relatif au canal.
Les décisions (BLOCK/REVIEW/ACCEPT) reposent sur les seuils F1/F2 calibrés sur validation.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from model import sources

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "model", "artifacts")

CHANNELS = {
    "card_banking": {
        "label": "Card Banking",
        "short": "BNK",
        "description": "Cartes bancaires — 28 composantes ACP, montant et calendrier.",
        "amount_col": "Amount",
        "required": ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"],
    },
    "mobile_money": {
        "label": "Mobile Money",
        "short": "MOB",
        "description": "Transferts et paiements mobiles — type, montant, calendrier.",
        "amount_col": "amount",
        "required": ["step", "type", "amount"],
    },
    "ecommerce": {
        "label": "E-commerce Payment",
        "short": "ECM",
        "description": "Paiements en ligne — catégorie, marchand, montant, distance.",
        "amount_col": "amt",
        "required": ["trans_date_trans_time", "merchant", "category", "amt", "dob",
                     "city_pop", "lat", "long", "merch_lat", "merch_long", "unix_time"],
    },
    "bank_transaction": {
        "label": "Bank Transaction (SN)",
        "short": "SNB",
        "description": "Transactions bancaires sénégalaises — type, statut, localisation, "
                       "montant et historique causal du client.",
        "amount_col": "Montant",
        "currency": "FCFA",
        "required": ["ID Clients", "Type de transaction", "Status operation",
                     "Localisation", "Date", "Montant"],
    },
}

RISK_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
RISK_COLORS = {
    "LOW": "#22C55E",
    "MEDIUM": "#2563EB",
    "HIGH": "#F59E0B",
    "CRITICAL": "#EF4444",
}
DECISION_COLORS = {"ACCEPT": "#22C55E", "REVIEW": "#F59E0B", "BLOCK": "#EF4444"}

FEATURE_LABELS = {
    "log_montant": "Montant (log)",
    "heure": "Heure de la transaction",
    "jour": "Jour",
    "jour_semaine": "Jour de la semaine",
    "est_weekend": "Transaction de week-end",
    "est_nuit": "Transaction nocturne",
    "age": "Âge du client",
    "distance_km": "Distance client / marchand",
    "city_pop_log": "Population de la ville",
    "nb_trans_avant": "Transactions antérieures du client",
    "nb_trans_passees": "Transactions antérieures du client",
    "nb_trans_7j": "Transactions sur les 7 derniers jours",
    "log_montant_moyen_7j": "Montant habituel sur 7 jours (log)",
    "ecart_log_montant_7j": "Écart au montant habituel (7 jours)",
    "log_seconds_depuis": "Délai depuis la transaction précédente",
}


def feature_label(col: str) -> str:
    label = FEATURE_LABELS.get(col)
    if label is not None:
        return label
    if col.startswith("categorie_"):
        return "Catégorie : " + col.replace("categorie_", "").replace("_", " ")
    if col.startswith("marchand_"):
        return "Marchand : " + col.replace("marchand_", "").replace("_", " ")
    if col.startswith("type_"):
        return "Type d'opération : " + col.replace("type_", "").replace("_", " ")
    if col.startswith("statut_"):
        return "Statut d'opération : " + col.replace("statut_", "").replace("_", " ")
    if col.startswith("loc_"):
        return "Localisation : " + col.replace("loc_", "").replace("_", " ")
    if col.startswith("V") and col[1:].isdigit():
        return f"Composante PCA {col}"
    return col


@lru_cache(maxsize=8)
def load_artifact(channel: str) -> dict:
    path = os.path.join(ARTIFACTS_DIR, f"{channel}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Artefact absent : {path}")
    return joblib.load(path)


def artifact_sha256(channel: str) -> str:
    path = os.path.join(ARTIFACTS_DIR, f"{channel}.pkl")
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def artifact_modified_at(channel: str) -> str:
    path = os.path.join(ARTIFACTS_DIR, f"{channel}.pkl")
    from datetime import datetime
    return datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M:%S")


def model_name(channel: str) -> str:
    return load_artifact(channel)["model_nom"]


def thresholds(channel: str) -> tuple[float, float]:
    a = load_artifact(channel)
    return float(a["best_threshold_f1"]), float(a["best_threshold_f2"])


@lru_cache(maxsize=8)
def reference_scores(channel: str) -> np.ndarray:
    proba = np.sort(np.asarray(load_artifact(channel)["eval_proba"], dtype=float))
    return proba


def percentile(channel: str, proba: float | np.ndarray) -> np.ndarray:
    ref = reference_scores(channel)
    values = np.atleast_1d(np.asarray(proba, dtype=float))
    ranks = np.searchsorted(ref, values, side="right") / max(len(ref), 1)
    return np.clip(ranks * 100.0, 0.0, 100.0)


@lru_cache(maxsize=8)
def score_bands(channel: str) -> dict:
    """Bandes fixes, alignées sur les seuils opérationnels.

    Le score brut est un rang percentile. Pour éviter que les seuils métier ne
    soient écrasés dans les derniers centièmes (classes très déséquilibrées), le
    score est projeté par morceaux : 0-60 = accepté, 60-90 = revue, 90-100 = blocage.
    """
    p_f1, p_f2 = thresholds(channel)
    q_f2 = float(percentile(channel, p_f2)[0])
    q_f1 = float(percentile(channel, p_f1)[0])
    return {
        "low_max": 60.0,
        "medium_max": 75.0,
        "high_max": 90.0,
        "p_f1": p_f1,
        "p_f2": p_f2,
        "q_f2": round(q_f2, 4),
        "q_f1": round(q_f1, 4),
    }


def risk_level(channel: str, score: float) -> str:
    b = score_bands(channel)
    if score < b["low_max"]:
        return "LOW"
    if score < b["medium_max"]:
        return "MEDIUM"
    if score < b["high_max"]:
        return "HIGH"
    return "CRITICAL"


def risk_level_from_probability(channel: str, proba: float) -> str:
    """Niveau de risque dérivé des seuils calibrés (règle documentée dans l'UI).

    proba >= seuil F1  -> HIGH (blocage recommandé)
    proba >= seuil F2  -> MEDIUM (revue recommandée)
    sinon              -> LOW (acceptation)
    """
    p_f1, p_f2 = thresholds(channel)
    if proba >= p_f1:
        return "HIGH"
    if proba >= p_f2:
        return "MEDIUM"
    return "LOW"


def score_from_probability(channel: str, proba: float | np.ndarray) -> np.ndarray:
    """Projette une probabilité interne sur une échelle de risque lisible 0-100.

    La projection est strictement croissante et préserve les décisions :
    score < 60  <=> ACCEPT ; 60 <= score < 90 <=> REVIEW ; score >= 90 <=> BLOCK.
    """
    b = score_bands(channel)
    values = np.atleast_1d(np.asarray(proba, dtype=float))
    ranks = percentile(channel, values)
    q_f2 = max(b["q_f2"], 1e-6)
    q_f1 = max(b["q_f1"], q_f2 + 1e-6)
    scores = np.empty_like(ranks, dtype=float)
    low = values < b["p_f2"]
    mid = (values >= b["p_f2"]) & (values < b["p_f1"])
    high = values >= b["p_f1"]
    scores[low] = 60.0 * (ranks[low] / q_f2)
    scores[mid] = 60.0 + 30.0 * ((ranks[mid] - q_f2) / max(q_f1 - q_f2, 1e-6))
    scores[high] = 90.0 + 10.0 * ((ranks[high] - q_f1) / max(100.0 - q_f1, 1e-6))
    scores[low] = np.clip(scores[low], 0.0, 59.99)
    scores[mid] = np.clip(scores[mid], 60.0, 89.99)
    scores[high] = np.clip(scores[high], 90.0, 100.0)
    return np.clip(scores, 0.0, 100.0)


def decision_for(channel: str, proba: float) -> str:
    p_f1, p_f2 = thresholds(channel)
    if proba >= p_f1:
        return "BLOCK"
    if proba >= p_f2:
        return "REVIEW"
    return "ACCEPT"


def probability(channel: str, features: pd.DataFrame) -> np.ndarray:
    art = load_artifact(channel)
    model = art["model"]
    X = features.reindex(columns=art["feature_columns"], fill_value=0).to_numpy(np.float32)
    # LightGBM conserve les noms de colonnes vus à l'entraînement (Column_0, ...) :
    # fournir un DataFrame nommé évite l'avertissement sklearn sans changer le résultat.
    names = getattr(model, "feature_names_in_", None)
    payload = pd.DataFrame(X, columns=list(names)) if names is not None else X
    p = model.predict_proba(payload)
    classes = list(model.classes_)
    return p[:, classes.index(1)] if 1 in classes else p[:, -1]


def score_prepared(channel: str, features: pd.DataFrame) -> pd.DataFrame:
    proba = probability(channel, features)
    scores = score_from_probability(channel, proba)
    return pd.DataFrame({
        "probability": proba,
        "score": np.round(scores, 2),
        "risk_level": [risk_level(channel, s) for s in scores],
        "decision": [decision_for(channel, p) for p in proba],
    })


def score_raw(channel: str, raw: pd.DataFrame) -> pd.DataFrame:
    art = load_artifact(channel)
    features = sources.preparer_lignes(channel, raw, art.get("etat"))
    return score_prepared(channel, features)


def score_feature_dict(channel: str, features: dict) -> dict:
    row = pd.DataFrame([features])
    result = score_prepared(channel, row).iloc[0].to_dict()
    result["signals"], result["explanation"] = explain(channel, features, result["decision"])
    return result


@lru_cache(maxsize=8)
def _reference_stats(channel: str) -> tuple[pd.DataFrame, np.ndarray]:
    art = load_artifact(channel)
    raw = art["echantillon_brut"]
    features = sources.preparer_lignes(channel, raw, art.get("etat"))
    features = features.reindex(columns=art["feature_columns"], fill_value=0)
    importance = getattr(art["model"], "feature_importances_", None)
    if importance is None:
        # HistGradientBoosting n'expose pas feature_importances_ : importance de
        # permutation sur un petit échantillon de référence, calculée une seule fois.
        try:
            from sklearn.inspection import permutation_importance
            y = None
            target_col = sources.CIBLE[channel]
            if target_col in raw.columns:
                y = raw[target_col].to_numpy()
            if y is not None and len(np.unique(y)) > 1:
                res = permutation_importance(
                    art["model"], features.to_numpy(np.float32), y,
                    scoring="average_precision", n_repeats=2, random_state=42,
                )
                importance = np.clip(res.importances_mean, 0, None)
            else:
                importance = np.ones(features.shape[1])
        except Exception:
            importance = np.ones(features.shape[1])
    importance = np.asarray(importance, dtype=float)
    if importance.sum() <= 0:
        importance = np.ones_like(importance)
    importance = importance / importance.sum()
    return features, importance


def explain(channel: str, features: dict, decision: str | None = None,
            top_n: int = 5) -> tuple[list[dict], str]:
    """Signaux contributifs : importance globale × écart au comportement de référence."""
    ref, importance = _reference_stats(channel)
    cols = list(ref.columns)
    values = np.array([float(features.get(c, 0.0)) for c in cols], dtype=float)
    med = ref.median(numeric_only=True).to_numpy(dtype=float)
    q75 = ref.quantile(0.75, numeric_only=True).to_numpy(dtype=float)
    q25 = ref.quantile(0.25, numeric_only=True).to_numpy(dtype=float)
    scale = np.where((q75 - q25) > 1e-9, q75 - q25, np.maximum(np.abs(med), 1.0))
    deviation = np.abs(values - med) / scale
    impact = importance * np.clip(deviation, 0, 8)
    order = np.argsort(-impact)[:top_n]

    signals = []
    for idx in order:
        col = cols[idx]
        label = feature_label(col)
        val = values[idx]
        direction = "au-dessus" if val > med[idx] else "en dessous"
        signals.append({
            "signal": label,
            "feature": col,
            "value": round(float(val), 4),
            "impact": round(float(impact[idx] / max(impact[order[0]], 1e-9) * 100), 1),
            "detail": f"Valeur {direction} de la référence du canal.",
        })

    return signals, build_explanation(channel, signals, decision)


def build_explanation(channel: str, signals: list[dict], decision: str | None = None) -> str:
    top = ", ".join(s["signal"].lower() for s in signals[:3]) or "aucun signal marquant"
    intro = {
        "BLOCK": "Le moteur recommande un blocage préventif.",
        "REVIEW": "Le moteur recommande une revue manuelle avant validation.",
        "ACCEPT": "Le moteur ne détecte pas de risque significatif.",
    }.get(decision or "", "Le moteur a évalué la transaction.")
    return (
        f"{intro} Les principaux signaux sont : {top}. "
        "La probabilité affichée estime le risque de fraude pour cette transaction ; "
        "toute décision de blocage définitive doit être confirmée par un analyste."
    )


def model_metadata(channel: str) -> dict:
    art = load_artifact(channel)
    from sklearn.metrics import roc_auc_score
    y = np.asarray(art["eval_y"]).astype(int)
    p = np.asarray(art["eval_proba"], dtype=float)
    return {
        "channel": channel,
        "label": CHANNELS[channel]["label"],
        "name": art["model_nom"],
        "auc_pr": float(art["metriques_test"]["auc_pr"]),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(art["metriques_test"]["precision"]),
        "recall": float(art["metriques_test"]["rappel"]),
        "f1": float(art["metriques_test"]["f1"]),
        "threshold_f1": float(art["best_threshold_f1"]),
        "threshold_f2": float(art["best_threshold_f2"]),
        "trained_at": artifact_modified_at(channel),
        "sha256": artifact_sha256(channel),
        "protocole": art["protocole"],
        "n_test": int(art["metriques_test"]["n"]),
    }


# ---------------------------------------------------------------------------
# Évaluation (courbes, CV, contexte clients jamais vus)
# ---------------------------------------------------------------------------
def eval_dataframe(channel: str) -> pd.DataFrame:
    """Échantillon d'évaluation : y réel, probabilité, et contexte si disponible."""
    art = load_artifact(channel)
    rows = art.get("eval_rows")
    if rows is not None:
        frame = rows.copy()
        if "proba" not in frame.columns:
            frame["proba"] = np.asarray(art["eval_proba"], dtype=float)
        if "y" not in frame.columns:
            frame["y"] = np.asarray(art["eval_y"], dtype=int)
        return frame
    return pd.DataFrame({
        "y": np.asarray(art["eval_y"], dtype=int),
        "proba": np.asarray(art["eval_proba"], dtype=float),
    })


def eval_meta(channel: str) -> dict:
    art = load_artifact(channel)
    meta = dict(art.get("eval_meta") or {})
    y = np.asarray(art.get("eval_y", []), dtype=int)
    meta.setdefault("n", int(len(y)))
    meta.setdefault("n_fraudes", int((y == 1).sum()))
    meta.setdefault("prevalence", float((y == 1).mean()) if len(y) else 0.0)
    meta.setdefault("grouped", False)
    return meta


def cv_results_frame(channel: str) -> pd.DataFrame:
    return pd.DataFrame(load_artifact(channel).get("cv_results") or [])


@lru_cache(maxsize=8)
def _tree_explainer(channel: str):
    import shap

    return shap.TreeExplainer(load_artifact(channel)["model"])


@lru_cache(maxsize=8)
def _permutation_explainer(channel: str):
    import shap

    art = load_artifact(channel)
    return shap.Explainer(
        art["model"].predict_proba, art["shap_background"], algorithm="permutation"
    )


@st.cache_resource(show_spinner=False)
def cached_artifact(channel: str) -> dict:
    """Artefact mis en cache pour la session Streamlit (modèle + métadonnées)."""
    return load_artifact(channel)


@st.cache_resource(show_spinner=False)
def cached_explainer(channel: str):
    """Explainer SHAP mis en cache : évite de reconstruire l'arbre à chaque clic."""
    return _tree_explainer(channel)


def shap_explain(channel: str, features: dict, top_n: int = 8):
    """Contributions SHAP pour une transaction.

    Retourne (payload, erreur) :
      - payload = {"base_value": float, "contributions": [...]} ;
      - erreur = None, "absent" (shap non installé) ou "unsupported" (modèle non géré).
    L'appelant affiche un message clair et retombe sur les signaux globaux.
    """
    try:
        import shap  # noqa: F401
    except Exception:
        return None, "absent"

    art = load_artifact(channel)
    cols = list(art["feature_columns"])
    values = np.array(
        [float(features.get(c, 0.0)) for c in cols], dtype=float
    ).reshape(1, -1)

    explainer = None
    shap_values = None
    try:
        explainer = cached_explainer(channel)
        shap_values = explainer.shap_values(values)
    except Exception:
        if art.get("shap_background") is None:
            return None, "unsupported"
        try:
            explainer = _permutation_explainer(channel)
            shap_values = explainer(values).values
        except Exception:
            return None, "unsupported"

    if isinstance(shap_values, list):
        shap_values = shap_values[-1] if len(shap_values) > 1 else shap_values[0]
    matrix = np.asarray(shap_values, dtype=float)
    if matrix.ndim == 3:
        matrix = matrix[..., -1]
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    row = matrix[0]

    base = getattr(explainer, "expected_value", 0.0)
    if isinstance(base, (list, tuple, np.ndarray)):
        base = float(np.asarray(base, dtype=float).ravel()[-1])
    else:
        base = float(base)

    order = np.argsort(-np.abs(row))[:top_n]
    contributions = [{
        "feature": cols[i],
        "signal": feature_label(cols[i]),
        "value": round(float(values[0, i]), 4),
        "contribution": round(float(row[i]), 6),
    } for i in order]
    return {"base_value": base, "contributions": contributions}, None
