"""Moteur ML : chargement des artefacts, scoring, niveaux de risque et explications.

Le « score de risque » (0-100) est un **rang percentile** calculé sur la distribution
de référence du modèle. Ce n'est PAS une probabilité de fraude : la probabilité interne
reste utilisée pour appliquer les seuils calibrés, mais l'interface n'affiche que le score.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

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
    "log_seconds_depuis": "Délai depuis la transaction précédente",
}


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
    X = features.reindex(columns=art["feature_columns"], fill_value=0).to_numpy(np.float32)
    p = art["model"].predict_proba(X)
    classes = list(art["model"].classes_)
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
        label = FEATURE_LABELS.get(col)
        if label is None:
            if col.startswith("categorie_"):
                label = "Catégorie : " + col.replace("categorie_", "").replace("_", " ")
            elif col.startswith("marchand_"):
                label = "Marchand : " + col.replace("marchand_", "").replace("_", " ")
            elif col.startswith("type_"):
                label = "Type d'opération : " + col.replace("type_", "")
            elif col.startswith("V"):
                label = f"Composante PCA {col}"
            else:
                label = col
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
        "Le score est un indice de risque relatif au canal, pas une probabilité de fraude ; "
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
