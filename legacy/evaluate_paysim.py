"""
Évaluation sur une seconde source de transactions financières NON bancaires : PaySim
(simulation de transactions de mobile money).

Pourquoi un protocole différent du jeu principal ?
    Dans PaySim, presque chaque compte émetteur n'apparaît qu'une seule fois : un découpage « par client »
    n'a donc pas de sens. Le protocole retenu est TEMPOREL : entraînement sur le début de la période,
    choix du seuil sur la période suivante, test sur la fin. C'est la situation réelle d'un système
    déployé (apprendre sur le passé, juger le futur).

Deux jeux de variables sont comparés pour mesurer un biais connu de la simulation (cohérence des
soldes) :
    complet      : type, montant, heure et variables de soldes
    sans_soldes  : type, montant et heure seulement

Usage (depuis la racine du projet) :
    python model/evaluate_paysim.py                       # cherche le fichier CSV dans data/
    python model/evaluate_paysim.py --csv data/PS_xxx.csv
    python model/evaluate_paysim.py --fraction-normales 0.2   # essai rapide (l'AUC-PR n'est alors plus comparable)

Le fichier PaySim n'est pas fourni : placez-le dans le dossier data/.
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLONNES = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest", "isFraud"]
TYPES_RISQUE = ["TRANSFER", "CASH_OUT"]   # les seules opérations où la fraude apparaît dans PaySim
GRAINE = 42


def esp(n):
    """Entier avec espace comme séparateur de milliers."""
    return f"{int(n):,}".replace(",", " ")


def trouver_csv(chemin):
    if chemin:
        return chemin
    for motif in ("PS_*.csv", "*paysim*.csv", "*PaySim*.csv"):
        trouves = sorted(glob.glob(os.path.join(BASE_DIR, "data", motif)))
        if trouves:
            return trouves[0]
    sys.exit("Fichier PaySim introuvable : placez-le dans data/ ou indiquez --csv.")


def construire_variables(df):
    """Variables sans information du futur : tout vient de la transaction elle-même."""
    X = pd.DataFrame(index=df.index)
    X["montant_log"] = np.log1p(df["amount"])
    X["heure"] = df["step"] % 24
    X["jour"] = (df["step"] // 24) % 7
    X["est_transfer"] = (df["type"] == "TRANSFER").astype(np.int8)
    # Variables de soldes (cohérence arithmétique : fragile, propre à la simulation)
    X["ecart_solde_emetteur"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    X["ecart_solde_destinataire"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    X["solde_emetteur_vide"] = ((df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)).astype(np.int8)
    X["part_du_solde"] = df["amount"] / (df["oldbalanceOrg"] + 1.0)
    return X.astype(np.float32)


JEUX = {
    "complet": None,
    "sans_soldes": ["montant_log", "heure", "jour", "est_transfer"],
}


def choisir_seuil(y, proba):
    p, r, s = precision_recall_curve(y, proba)
    if len(s) == 0:
        return 0.5
    f1 = np.divide(2 * p[:-1] * r[:-1], p[:-1] + r[:-1], out=np.zeros_like(s), where=(p[:-1] + r[:-1]) > 0)
    return float(s[np.argmax(f1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--fraction-normales", type=float, default=1.0,
                        help="part des transactions normales conservées (1.0 = toutes)")
    args = parser.parse_args()

    from xgboost import XGBClassifier

    chemin = trouver_csv(args.csv)
    print(f"Lecture de {chemin} ...")
    df = pd.read_csv(chemin, usecols=COLONNES)
    print(f"{esp(len(df))} transactions lues, dont {esp(df['isFraud'].sum())} fraudes.")

    df = df[df["type"].isin(TYPES_RISQUE)].reset_index(drop=True)
    if args.fraction_normales < 1.0:
        rng = np.random.default_rng(GRAINE)
        garder = (df["isFraud"] == 1) | (rng.random(len(df)) < args.fraction_normales)
        df = df[garder].reset_index(drop=True)
        print(f"ATTENTION : {args.fraction_normales:.0%} des transactions normales conservées ; "
              "la prévalence des fraudes est gonflée, l'AUC-PR n'est pas comparable.")
    y = df["isFraud"].to_numpy()
    X = construire_variables(df)
    print(f"Périmètre TRANSFER et CASH_OUT : {esp(len(df))} transactions, {esp(y.sum())} fraudes "
          f"({y.mean() * 100:.2f} %).")

    # ---- Découpage temporel : 60 % entraînement, 15 % validation (seuil), 25 % test ----
    q60, q75 = df["step"].quantile([0.60, 0.75])
    i_tr, i_va, i_te = (df["step"] <= q60).to_numpy(), ((df["step"] > q60) & (df["step"] <= q75)).to_numpy(), \
        (df["step"] > q75).to_numpy()
    print(f"Entraînement : étapes <= {q60:.0f} ({esp(i_tr.sum())} lignes, {esp(y[i_tr].sum())} fraudes) | "
          f"Validation : {esp(i_va.sum())} ({esp(y[i_va].sum())}) | "
          f"Test : {esp(i_te.sum())} ({esp(y[i_te].sum())})\n")
    prevalence = y[i_te].mean()

    lignes = []
    for nom, colonnes in JEUX.items():
        cols = colonnes or list(X.columns)
        modele = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                               eval_metric="logloss", random_state=GRAINE, n_jobs=-1)
        modele.fit(X.loc[i_tr, cols], y[i_tr], sample_weight=compute_sample_weight("balanced", y[i_tr]))
        seuil = choisir_seuil(y[i_va], modele.predict_proba(X.loc[i_va, cols])[:, 1])
        proba_te = modele.predict_proba(X.loc[i_te, cols])[:, 1]
        pred = (proba_te >= seuil).astype(int)
        lignes.append({
            "Jeu de variables": nom,
            "AUC-PR": average_precision_score(y[i_te], proba_te),
            "Rappel": recall_score(y[i_te], pred, zero_division=0),
            "Précision": precision_score(y[i_te], pred, zero_division=0),
            "F1": f1_score(y[i_te], pred, zero_division=0),
            "Alertes": int(pred.sum()),
            "Fraudes retrouvées": int(((pred == 1) & (y[i_te] == 1)).sum()),
            "Seuil": seuil,
        })
        print(f"{nom:12s} AUC-PR={lignes[-1]['AUC-PR']:.3f}  rappel={lignes[-1]['Rappel']:.3f}  "
              f"précision={lignes[-1]['Précision']:.3f}  F1={lignes[-1]['F1']:.3f}  "
              f"alertes={lignes[-1]['Alertes']}  (fraudes retrouvées : {lignes[-1]['Fraudes retrouvées']} "
              f"sur {int(y[i_te].sum())})")

    sortie = os.path.join(BASE_DIR, "model", "paysim_results.csv")
    pd.DataFrame(lignes).to_csv(sortie, index=False)
    print(f"\nRepère : un classement au hasard donnerait une AUC-PR d'environ {prevalence:.4f}.")
    print("Lecture : l'écart entre 'complet' et 'sans_soldes' mesure la part de la performance due à la "
          "cohérence arithmétique des soldes, propre à la simulation et peu réaliste.")
    print(f"Résultats : {sortie}")


if __name__ == "__main__":
    main()
