"""
Entraînement des modèles de détection de fraude sur les 4 sources brutes.

Sources :
    - card_banking      : data/raw/card_banking/creditcard.csv
    - ecommerce         : data/raw/ecommerce/fraudTrain.csv + fraudTest.csv
    - mobile_money      : data/raw/mobile_money/paysim dataset.csv
    - bank_transaction  : data/raw/bank_transaction/Bank_transaction.csv

Pour chaque source :
    1. charge les données par blocs (splits temporels définis dans sources.py) ;
    2. entraîne des modèles candidats sur le jeu d'entraînement complet ;
    3. sélectionne le meilleur sur la validation (AUC-PR, classe Fraude=1) ;
    4. calibre un seuil F1 sur la validation (jamais sur le test) ;
    5. évalue sur le test ;
    6. sauvegarde model/artifacts/<source>.pkl.

Usage :
    python model/train_sources.py                  # toutes les sources
    python model/train_sources.py --source card_banking
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import sources  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "model", "artifacts")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM = True
except Exception:
    LIGHTGBM = False

try:
    from xgboost import XGBClassifier
    XGBOOST = True
except Exception:
    XGBOOST = False


def candidats(y_train: np.ndarray):
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale = neg / max(pos, 1)
    models = {
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, learning_rate=0.05,
            class_weight="balanced", random_state=42,
        ),
    }
    if LIGHTGBM:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale, random_state=42, n_jobs=-1, verbosity=-1,
        )
    if XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale, eval_metric="aucpr",
            random_state=42, n_jobs=-1, tree_method="hist",
        )
    return models


def proba_fraude(model, X):
    p = model.predict_proba(X)
    # classe positive = 1
    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        if 1 in classes:
            return p[:, classes.index(1)]
    return p[:, -1]


def choisir_seuil(y, proba, beta=1.0):
    p, r, s = precision_recall_curve(y, proba)
    if len(s) == 0:
        return 0.5
    p, r = p[:-1], r[:-1]
    b2 = beta * beta
    f = np.divide((1 + b2) * p * r, b2 * p + r, out=np.zeros_like(s), where=(b2 * p + r) > 0)
    return float(s[int(np.argmax(f))])


def metriques(y, proba, seuil):
    pred = (proba >= seuil).astype(int)
    return {
        "seuil": round(float(seuil), 6),
        "auc_pr": round(float(average_precision_score(y, proba)), 4),
        "rappel": round(float(recall_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "alertes": int(pred.sum()),
        "fraudes": int((y == 1).sum()),
        "n": int(len(y)),
    }


def validation_croisee(jeu, n_splits: int = 5, n_repeats: int = 2) -> list[dict]:
    """Validation croisée répétée PAR CLIENT (clients jamais vus à l'entraînement).

    Retourne une ligne par (répétition, pli, modèle). Les sources sans identifiant
    client stable ne sont pas évaluées ici : leur test reste temporel.
    """
    if jeu.groups is None:
        return []
    lignes: list[dict] = []
    for repetition in range(n_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=42 + repetition
        )
        for pli, (idx_tr, idx_te) in enumerate(
            splitter.split(jeu.X, jeu.y, jeu.groups), start=1
        ):
            if int(jeu.y[idx_tr].sum()) == 0 or int(jeu.y[idx_te].sum()) == 0:
                continue
            y_tr = jeu.y[idx_tr]
            for nom, modele in candidats(y_tr).items():
                modele.fit(jeu.X[idx_tr], y_tr)
                proba = proba_fraude(modele, jeu.X[idx_te])
                pred = (proba >= 0.5).astype(int)
                lignes.append({
                    "repetition": repetition + 1,
                    "pli": pli,
                    "modele": nom,
                    "rappel": round(float(recall_score(jeu.y[idx_te], pred, zero_division=0)), 4),
                    "precision": round(float(precision_score(jeu.y[idx_te], pred, zero_division=0)), 4),
                    "f1": round(float(f1_score(jeu.y[idx_te], pred, zero_division=0)), 4),
                    "auc_pr": round(float(average_precision_score(jeu.y[idx_te], proba)), 4),
                })
    return lignes


def entrainer_source(nom_source: str):
    print("=" * 72)
    print(f"SOURCE : {nom_source} — {sources.LIBELLES[nom_source]}")
    print("=" * 72)
    jeu = sources.charger(nom_source)
    # Petit échantillon brut conservé dans l'artefact : l'app n'a plus besoin des Gros CSV
    # pour afficher le dashboard / l'aperçu des données.
    echantillon_brut = sources.lire_brut(nom_source, nrows=500)
    if nom_source == "bank_transaction":
        # L'aperçu conservé dans l'artefact ne doit contenir aucun identifiant.
        echantillon_brut = echantillon_brut.drop(
            columns=["ID Clients", "Numero de compte", "Identifiant operation"],
            errors="ignore",
        )
    Xtr, ytr = jeu.X[jeu.train], jeu.y[jeu.train]
    Xva, yva = jeu.X[jeu.val], jeu.y[jeu.val]
    Xte, yte = jeu.X[jeu.test], jeu.y[jeu.test]
    print(f"Lignes : total={jeu.n_lignes} train={len(ytr)} val={len(yva)} test={len(yte)}")
    print(f"Fraudes : train={int(ytr.sum())} val={int(yva.sum())} test={int(yte.sum())}")
    print(f"Features : {len(jeu.feature_columns)}")
    print(f"Protocole : {sources.PROTOCOLE[nom_source]}")

    comparaison = []
    meilleur_nom, meilleur_ap, meilleur_modele, meilleure_proba_val = None, -1.0, None, None
    for nom, modele in candidats(ytr).items():
        print(f"\n-> {nom} ...")
        modele.fit(Xtr, ytr)
        pv = proba_fraude(modele, Xva)
        ap = float(average_precision_score(yva, pv))
        m_defaut = metriques(yva, pv, 0.5)
        comparaison.append({"Modèle": nom, "AUC-PR val": round(ap, 4), **{k: m_defaut[k] for k in ["rappel", "precision", "f1"]}})
        print(f"   AUC-PR val={ap:.4f} rappel@0.5={m_defaut['rappel']:.3f} precision@0.5={m_defaut['precision']:.3f}")
        if ap > meilleur_ap:
            meilleur_nom, meilleur_ap, meilleur_modele, meilleure_proba_val = nom, ap, modele, pv

    seuil_f1 = choisir_seuil(yva, meilleure_proba_val, beta=1.0)
    seuil_f2 = choisir_seuil(yva, meilleure_proba_val, beta=2.0)
    print(f"\nModèle retenu : {meilleur_nom} (AUC-PR val={meilleur_ap:.4f})")
    print(f"Seuil F1={seuil_f1:.4f}  Seuil F2={seuil_f2:.4f}")

    pte = proba_fraude(meilleur_modele, Xte)
    # Petit échantillon de test conservé pour reafficher les courbes dans l'app sans relire
    # plusieurs Go de CSV à chaque visite.
    rng = np.random.default_rng(42)
    idx_eval = rng.choice(len(yte), size=min(50_000, len(yte)), replace=False)
    eval_y = yte[idx_eval].astype(np.int8)
    eval_proba = pte[idx_eval].astype(np.float32)
    m_f1 = metriques(yte, pte, seuil_f1)
    m_f2 = metriques(yte, pte, seuil_f2)
    pred = (pte >= seuil_f1).astype(int)
    rapport = classification_report(yte, pred, target_names=["Non-Fraude", "Fraude"], output_dict=True, zero_division=0)
    cm = confusion_matrix(yte, pred).tolist()
    print(f"TEST F1 : AUC-PR={m_f1['auc_pr']} rappel={m_f1['rappel']} precision={m_f1['precision']} f1={m_f1['f1']}")
    print(f"TEST F2 : rappel={m_f2['rappel']} precision={m_f2['precision']} f1={m_f2['f1']}")

    # Contexte non sensible aligné sur l'échantillon d'évaluation : sert au
    # dashboard (entonnoir, activité hebdomadaire, file d'alertes prioritaire).
    eval_rows = None
    eval_meta = {
        "grouped": bool(jeu.grouped_split),
        "n": int(len(eval_y)),
        "n_fraudes": int((eval_y == 1).sum()),
        "prevalence": round(float((eval_y == 1).mean()), 6),
    }
    if jeu.context is not None:
        eval_rows = jeu.context.iloc[jeu.test].reset_index(drop=True).iloc[idx_eval].reset_index(drop=True).copy()
        eval_rows["proba"] = eval_proba
        eval_rows["y"] = eval_y
        eval_meta["n_clients"] = int(eval_rows["client"].nunique())
        eval_meta["n_clients_fraude"] = int(
            eval_rows.loc[eval_rows["y"] == 1, "client"].nunique()
        )

    print("\nValidation croisée 5x2 par client ...")
    cv_results = validation_croisee(jeu)
    cv_resume = []
    if cv_results:
        cv_df = pd.DataFrame(cv_results)
        cv_resume = (
            cv_df.groupby("modele")[["auc_pr", "f1", "rappel", "precision"]]
            .agg(["mean", "std"]).round(4).reset_index().to_dict("records")
        )
        print(cv_df.groupby("modele")[["auc_pr", "f1"]].agg(["mean", "std"]).round(4).to_string())

    # Contexte de fond pour SHAP (petit échantillon, jamais de données brutes sensibles).
    rng_bg = np.random.default_rng(7)
    bg_idx = rng_bg.choice(len(Xtr), size=min(100, len(Xtr)), replace=False)
    shap_background = Xtr[bg_idx].astype(np.float32)

    artefact = {
        "version": 4,
        "source": nom_source,
        "source_libelle": sources.LIBELLES[nom_source],
        "protocole": sources.PROTOCOLE[nom_source],
        "model": meilleur_modele,
        "model_nom": meilleur_nom,
        "feature_columns": jeu.feature_columns,
        "etat": jeu.etat,
        "best_threshold_f1": seuil_f1,
        "best_threshold_f2": seuil_f2,
        "comparaison_modeles": comparaison,
        "metriques_val": {"seuil_f1": metriques(yva, meilleure_proba_val, seuil_f1), "seuil_f2": metriques(yva, meilleure_proba_val, seuil_f2)},
        "metriques_test": m_f1,
        "metriques_test_f2": m_f2,
        "metriques_clients_test": m_f1,
        "rapport_test": rapport,
        "matrice_confusion_test": cm,
        "eval_y": eval_y,
        "eval_proba": eval_proba,
        "eval_rows": eval_rows,
        "eval_meta": eval_meta,
        "cv_results": cv_results,
        "shap_background": shap_background,
        "details_source": jeu.details,
        "echantillon_brut": echantillon_brut,
        "classes": ["Non-Fraude", "Fraude"],
    }
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    chemin = os.path.join(ARTIFACTS_DIR, f"{nom_source}.pkl")
    joblib.dump(artefact, chemin)
    resume = {k: artefact[k] for k in [
        "source", "model_nom", "best_threshold_f1", "metriques_test",
        "metriques_clients_test", "comparaison_modeles", "eval_meta",
        "details_source",
    ]}
    with open(os.path.join(ARTIFACTS_DIR, f"{nom_source}.json"), "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2)
    print(f"Sauvegardé : {chemin}")
    return artefact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=list(sources.CHEMINS.keys()), default=None)
    args = parser.parse_args()
    cibles = [args.source] if args.source else list(sources.CHEMINS.keys())
    for s in cibles:
        entrainer_source(s)
    print("\nTerminé.")


if __name__ == "__main__":
    main()
