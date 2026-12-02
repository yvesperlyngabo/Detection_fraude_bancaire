"""
Applique à app.py les correctifs convenus (lecture et écriture en UTF-8, fins de ligne conservées) :
  1. get_test_split recalcule le MÊME jeu de test que l'entraînement v2 (clients mis de côté) ;
  2. l'icône de la page « Entraînement ML » (rendue de façon incorrecte) est remplacée ;
  3. le message d'entraînement automatique annonce la vraie durée ;
  4. le texte du bas de la barre latérale décrit la méthode d'évaluation actuelle ;
  5. un avertissement sans effet (noms de variables avec LightGBM) n'encombre plus la console.

Usage (depuis la racine du projet) :
    python appliquer_correctifs_app.py
Chaque correctif affiche s'il a été appliqué, déjà présent ou introuvable.
"""
from pathlib import Path

CHEMIN = Path("app.py")

ANCIEN_SPLIT = """    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_test, y_test"""

NOUVEAU_SPLIT = """    clients_test = artefacts.get("clients_test")
    if clients_test is not None:
        # Modèle v2 : le jeu de test est un ensemble de clients mis de côté à l'entraînement
        masque = df_clean["ID Clients"].astype(str).isin(clients_test).to_numpy()
        return X[masque], y[masque]

    # Ancien modèle (v1) : même découpage aléatoire qu'à l'entraînement
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_test, y_test"""


ANCIEN_PIED = """st.sidebar.caption(
    "Application développée à partir du pipeline validé dans le notebook "
    "`detection_fraude_bancaire.ipynb`."
)"""

NOUVEAU_PIED = """st.sidebar.caption(
    "Performances mesurées par validation croisée par client, "
    "sur des clients jamais vus à l'entraînement."
)"""


FILTRE_AVERTISSEMENT = """import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")
"""


def main():
    with open(CHEMIN, encoding="utf-8", newline="") as f:
        texte = f.read()
    eol = "\r\n" if "\r\n" in texte else "\n"
    en_eol = lambda s: s.replace("\n", eol)

    # 1. Jeu de test
    if "clients_test" in texte:
        print("1. get_test_split : correctif déjà présent.")
    elif en_eol(ANCIEN_SPLIT) in texte:
        texte = texte.replace(en_eol(ANCIEN_SPLIT), en_eol(NOUVEAU_SPLIT))
        print("1. get_test_split : correctif appliqué.")
    else:
        print("1. get_test_split : bloc introuvable, à modifier à la main (voir le message d'explication).")

    # 2. Icône de navigation
    n = texte.count("🤖 Entraînement ML")
    if n:
        texte = texte.replace("🤖 Entraînement ML", "🧠 Entraînement ML")
        print(f"2. Icône de navigation : {n} occurrence(s) remplacée(s).")
    else:
        print("2. Icône de navigation : déjà remplacée ou introuvable.")

    # 3. Message d'entraînement automatique
    ancien_msg = "(quelques dizaines de secondes, une seule fois)"
    if ancien_msg in texte:
        texte = texte.replace(ancien_msg, "(plusieurs minutes, une seule fois)")
        print("3. Message d'entraînement : mis à jour.")
    else:
        print("3. Message d'entraînement : déjà mis à jour ou introuvable.")

    # 4. Texte du bas de la barre latérale
    if en_eol(ANCIEN_PIED) in texte:
        texte = texte.replace(en_eol(ANCIEN_PIED), en_eol(NOUVEAU_PIED))
        print("4. Bas de la barre latérale : texte mis à jour.")
    elif "validation croisée par client" in texte:
        print("4. Bas de la barre latérale : déjà mis à jour.")
    else:
        print("4. Bas de la barre latérale : bloc introuvable, à modifier à la main.")

    # 5. Avertissement sans effet de scikit-learn avec LightGBM
    if "X does not have valid feature names" in texte:
        print("5. Avertissement LightGBM : filtre déjà présent.")
    else:
        marqueur = en_eol("import streamlit as st\n")
        if marqueur in texte:
            texte = texte.replace(marqueur, marqueur + en_eol(FILTRE_AVERTISSEMENT), 1)
            print("5. Avertissement LightGBM : filtre ajouté.")
        else:
            print("5. Avertissement LightGBM : ligne d'import introuvable, rien n'a été modifié.")

    with open(CHEMIN, "w", encoding="utf-8", newline="") as f:
        f.write(texte)


if __name__ == "__main__":
    main()
