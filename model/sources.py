"""
Adaptateurs pour les trois sources de données brutes :

    data/raw/card_banking/creditcard.csv
    data/raw/ecommerce/fraudTrain.csv + fraudTest.csv
    data/raw/mobile_money/paysim dataset.csv

Chaque source expose :
    - `charger(source)`         : features (float32), cible binaire, masques train/val/test, état d'encodage ;
    - `preparer_lignes(source, df, etat)` : mêmes features pour un batch de prédiction.

Les données sont lues par blocs pour rester dans la mémoire disponible (~2,7 Go).
Les splits sont temporels : jamais de tirage aléatoire, afin de refléter une mise en production.

Conventions :
    y = 1  -> Fraude
    y = 0  -> Non-Fraude
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

CHEMINS = {
    "card_banking": [os.path.join(RAW_DIR, "card_banking", "creditcard.csv")],
    "ecommerce": [
        os.path.join(RAW_DIR, "ecommerce", "fraudTrain.csv"),
        os.path.join(RAW_DIR, "ecommerce", "fraudTest.csv"),
    ],
    "mobile_money": [os.path.join(RAW_DIR, "mobile_money", "paysim dataset.csv")],
}

CIBLE = {
    "card_banking": "Class",
    "ecommerce": "is_fraud",
    "mobile_money": "isFraud",
}

LIBELLES = {
    "card_banking": "Cartes bancaires (creditcard)",
    "ecommerce": "E-commerce (fraudTrain / fraudTest)",
    "mobile_money": "Mobile money (PaySim)",
}

PROTOCOLE = {
    "card_banking": "Découpage temporel 70 % / 15 % / 15 % sur Time (≈48 h).",
    "ecommerce": "fraudTrain (2019-01 → 2020-06) : 85 % train / 15 % validation ; "
                 "fraudTest (2020-06 → 2020-12) : test final distinct.",
    "mobile_money": "PaySim : 60 % train / 15 % validation / 25 % test sur step (maximum 743 h). "
                    "isFlaggedFraud exclu (fuite de label) ; soldes exclus (artefact de simulation "
                    "donnant des scores quasi parfaits mais non transposables).",
}


@dataclass
class JeuSource:
    source: str
    X: np.ndarray
    y: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    feature_columns: list[str]
    etat: dict = field(default_factory=dict)
    n_lignes: int = 0
    details: dict = field(default_factory=dict)


def _nb_lignes(chemin: str) -> int:
    with open(chemin, "r", encoding="utf-8", errors="replace") as f:
        return max(sum(1 for _ in f) - 1, 0)


def _haversine(lat1, lon1, lat2, lon2):
    """Distance en km entre client et marchand (deux séries pandas alignées)."""
    r = 6371.0
    a1, a2 = np.radians(lat1.to_numpy(float)), np.radians(lat2.to_numpy(float))
    dlat = a2 - a1
    dlon = np.radians(lon2.to_numpy(float)) - np.radians(lon1.to_numpy(float))
    h = np.sin(dlat / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


# ---------------------------------------------------------------------------
# Cartes bancaires
# ---------------------------------------------------------------------------
COLONNES_CARD = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def _features_card(df: pd.DataFrame, etat: dict | None = None):
    X = pd.DataFrame(index=df.index)
    X["log_montant"] = np.log1p(df["Amount"].astype(float))
    t = df["Time"].astype(float)
    X["heure"] = ((t // 3600) % 24).astype(np.float32)
    X["jour"] = (t // 86400).astype(np.float32)
    for i in range(1, 29):
        X[f"V{i}"] = df[f"V{i}"].astype(np.float32)
    return X.astype(np.float32), {}


def charger_card(chunksize: int = 200_000) -> JeuSource:
    chemin = CHEMINS["card_banking"][0]
    n = _nb_lignes(chemin)
    X0, _ = _features_card(pd.read_csv(chemin, nrows=1))
    n_features = X0.shape[1]
    X = np.empty((n, n_features), dtype=np.float32)
    y = np.empty(n, dtype=np.int8)
    temps = np.empty(n, dtype=np.float32)

    i = 0
    for chunk in pd.read_csv(chemin, usecols=COLONNES_CARD, chunksize=chunksize):
        bloc, _ = _features_card(chunk)
        m = len(bloc)
        X[i:i + m] = bloc.to_numpy(np.float32)
        y[i:i + m] = chunk["Class"].to_numpy(np.int8)
        temps[i:i + m] = chunk["Time"].to_numpy(np.float32)
        i += m

    ordre = np.argsort(temps, kind="stable")
    a, b = int(n * 0.70), int(n * 0.85)
    train, val, test = ordre[:a], ordre[a:b], ordre[b:]
    return JeuSource(
        "card_banking", X, y, train, val, test, list(X0.columns), {}, n,
        {"time_min": float(temps.min()), "time_max": float(temps.max())},
    )


# ---------------------------------------------------------------------------
# E-commerce
# ---------------------------------------------------------------------------
COLONNES_ECOM = [
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "dob",
    "city_pop", "lat", "long", "merch_lat", "merch_long", "unix_time", "is_fraud",
]

_NB_CATEGORIES = 14   # toutes les catégories du jeu sont conservées
_NB_MARCHANDS = 20    # les 20 marchands les plus fréquents, le reste -> "Autre"


def _etat_ecommerce(chunksize: int = 200_000) -> dict:
    cats, marchands = {}, {}
    for chunk in pd.read_csv(
        CHEMINS["ecommerce"][0], usecols=["category", "merchant"], chunksize=chunksize
    ):
        for k, v in chunk["category"].value_counts().items():
            cats[k] = cats.get(k, 0) + int(v)
        for k, v in chunk["merchant"].value_counts().items():
            marchands[k] = marchands.get(k, 0) + int(v)
    categories = sorted(cats, key=lambda k: (-cats[k], k))[:_NB_CATEGORIES]
    top_marchands = sorted(marchands, key=lambda k: (-marchands[k], k))[:_NB_MARCHANDS]
    return {"categories": categories, "marchands": top_marchands}


def _features_ecommerce(df: pd.DataFrame, etat: dict, historique: dict | None = None):
    date = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
    if "dob" in df.columns:
        dob = pd.to_datetime(df["dob"], errors="coerce")
        age = ((date - dob).dt.days / 365.25).clip(18, 100).fillna(40)
    elif "age" in df.columns:
        # Les échantillons de démonstration stockent l'âge déjà calculé afin
        # qu'aucune date de naissance ne soit conservée dans les artefacts.
        age = df["age"].astype(float).clip(18, 100).fillna(40)
    else:
        age = pd.Series(40.0, index=df.index)

    X = pd.DataFrame(index=df.index)
    X["log_montant"] = np.log1p(df["amt"].astype(float))
    h = date.dt.hour.fillna(0).astype(float)
    j = date.dt.dayofweek.fillna(0).astype(float)
    X["heure"] = h
    X["jour_semaine"] = j
    X["est_weekend"] = j.isin([5, 6]).astype(float)
    X["est_nuit"] = ((h >= 22) | (h < 6)).astype(float)
    X["age"] = age
    X["distance_km"] = _haversine(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    X["city_pop_log"] = np.log1p(df["city_pop"].astype(float))

    # Fréquence client CAUSALE : seul le passé de la transaction est utilisé.
    unix = df["unix_time"].astype(np.int64)
    if historique is None:
        # Batch de prédiction sans historique : on n'invente pas de vélocité.
        X["nb_trans_avant"] = 0.0
        X["log_seconds_depuis"] = 0.0
    else:
        nb_avant, secondes = [], []
        for client, t in zip(df["cc_num"].astype(str), unix):
            c, last = historique.get(client, (0, None))
            nb_avant.append(c)
            secondes.append(0 if last is None else max(int(t) - int(last), 0))
            historique[client] = (c + 1, int(t))
        X["nb_trans_avant"] = np.asarray(nb_avant, dtype=np.float32)
        X["log_seconds_depuis"] = np.log1p(np.asarray(secondes, dtype=np.float32))

    cat = df["category"].astype(str)
    for c in etat["categories"]:
        X[f"categorie_{c}"] = (cat == c).astype(np.float32)
    merch = df["merchant"].astype(str)
    for m in etat["marchands"]:
        X[f"marchand_{m}"] = (merch == m).astype(np.float32)
    X["marchand_autre"] = (~merch.isin(etat["marchands"])).astype(np.float32)
    return X.astype(np.float32), etat


def charger_ecommerce(chunksize: int = 200_000) -> JeuSource:
    etat = _etat_ecommerce(chunksize)
    n_train = _nb_lignes(CHEMINS["ecommerce"][0])
    n_test = _nb_lignes(CHEMINS["ecommerce"][1])
    n = n_train + n_test
    nb_features = 10 + len(etat["categories"]) + len(etat["marchands"]) + 1

    X = np.empty((n, nb_features), dtype=np.float32)
    y = np.empty(n, dtype=np.int8)
    historique: dict[str, tuple[int, int]] = {}
    i = 0
    for chemin in CHEMINS["ecommerce"]:
        for chunk in pd.read_csv(chemin, usecols=COLONNES_ECOM, chunksize=chunksize):
            # Le fichier d'entraînement est trié par date ; on garantit l'ordre chronologique.
            chunk = chunk.sort_values("unix_time", kind="stable")
            bloc, _ = _features_ecommerce(chunk, etat, historique)
            m = len(bloc)
            X[i:i + m] = bloc.to_numpy(np.float32)
            y[i:i + m] = chunk["is_fraud"].to_numpy(np.int8)
            i += m

    colonnes = list(bloc.columns)
    a = int(n_train * 0.85)
    train = np.arange(a)
    val = np.arange(a, n_train)
    test = np.arange(n_train, n)
    return JeuSource(
        "ecommerce", X, y, train, val, test, colonnes, etat, n,
        {"n_train_fichier": n_train, "n_test_fichier": n_test,
         "test_periode": "2020-06-21 → 2020-12-31"},
    )


def preparer_ecommerce_batch(df: pd.DataFrame, etat: dict) -> pd.DataFrame:
    """Features pour un batch arbitraire (pas d'historique client fourni)."""
    X, _ = _features_ecommerce(df, etat, historique=None)
    return X


# ---------------------------------------------------------------------------
# Mobile money / PaySim
# ---------------------------------------------------------------------------
COLONNES_PAYSIM = ["step", "type", "amount", "isFraud"]
_TYPES_Paysim = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def _features_paysim(df: pd.DataFrame, etat: dict | None = None):
    """Variables transposables : type, montant et calendrier uniquement.

    Les colonnes de soldes ne sont pas utilisées : dans PaySim leur cohérence arithmétique
    permet de reconnaître les fraudes presque parfaitement, ce qui ne reflète pas un vrai
    système de paiement. `isFlaggedFraud` est une fuite de label et est exclu en amont.
    """
    X = pd.DataFrame(index=df.index)
    X["log_montant"] = np.log1p(df["amount"].astype(float))
    step = df["step"].astype(np.float32)
    X["heure"] = (step % 24).astype(np.float32)
    X["jour"] = (step // 24).astype(np.float32)
    typ = df["type"].astype(str)
    for t in _TYPES_Paysim:
        X[f"type_{t}"] = (typ == t).astype(np.float32)
    return X.astype(np.float32), {}


def charger_paysim(chunksize: int = 200_000) -> JeuSource:
    chemin = CHEMINS["mobile_money"][0]
    n = _nb_lignes(chemin)
    X0, _ = _features_paysim(pd.read_csv(chemin, nrows=1))
    n_features = X0.shape[1]
    X = np.empty((n, n_features), dtype=np.float32)
    y = np.empty(n, dtype=np.int8)
    step = np.empty(n, dtype=np.int16)

    i = 0
    for chunk in pd.read_csv(chemin, usecols=COLONNES_PAYSIM, chunksize=chunksize):
        bloc, _ = _features_paysim(chunk)
        m = len(bloc)
        X[i:i + m] = bloc.to_numpy(np.float32)
        y[i:i + m] = chunk["isFraud"].to_numpy(np.int8)
        step[i:i + m] = chunk["step"].to_numpy(np.int16)
        i += m

    q60, q75 = np.quantile(step, [0.60, 0.75])
    train = np.where(step <= q60)[0]
    val = np.where((step > q60) & (step <= q75))[0]
    test = np.where(step > q75)[0]
    return JeuSource(
        "mobile_money", X, y, train, val, test, list(X0.columns), {}, n,
        {"step_min": int(step.min()), "step_max": int(step.max()),
         "q60": float(q60), "q75": float(q75),
         "types": _TYPES_Paysim,
         "variables_exclues": ["isFlaggedFraud", "soldes (artefact de simulation)"]},
    )


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------
def charger(source: str, chunksize: int = 200_000) -> JeuSource:
    if source == "card_banking":
        return charger_card(chunksize)
    if source == "ecommerce":
        return charger_ecommerce(chunksize)
    if source == "mobile_money":
        return charger_paysim(chunksize)
    raise ValueError(f"Source inconnue : {source}")


def preparer_lignes(source: str, df: pd.DataFrame, etat: dict | None = None) -> pd.DataFrame:
    """Transforme un batch de lignes brutes dans le schéma de la source."""
    if source == "card_banking":
        X, _ = _features_card(df)
    elif source == "ecommerce":
        X = preparer_ecommerce_batch(df, etat or {})
    elif source == "mobile_money":
        X, _ = _features_paysim(df)
    else:
        raise ValueError(f"Source inconnue : {source}")
    return X
