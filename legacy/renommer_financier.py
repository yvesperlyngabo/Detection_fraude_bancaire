"""
Remplace le vocabulaire « bancaire » par « financier » dans les textes de l'application
(fichiers .py et README.md), pour correspondre au sujet : détection des fraudes FINANCIÈRES.

Usage (depuis la racine du projet) :
    python renommer_financier.py            # applique les remplacements
    python renommer_financier.py --simuler  # montre ce qui changerait, sans rien écrire

Seules les expressions « <nom féminin> bancaire(s) » sont remplacées (fraude, transaction,
données, surveillance, détection) ; la casse et le pluriel sont conservés. Les autres
occurrences de « banc… » sont listées à la fin pour décision manuelle.
Les fichiers sont lus et écrits en UTF-8, fins de ligne conservées (accents et emojis intacts).
"""
import re
import sys
from pathlib import Path

NOMS = r"(fraudes?|transactions?|donn[ée]es|surveillance|d[ée]tection)"
MOTIF = re.compile(NOMS + r"(\s+)(bancaires?)", re.IGNORECASE)


def adjectif_financier(bancaire: str) -> str:
    pluriel = bancaire.lower().endswith("s")
    base = "financières" if pluriel else "financière"
    if bancaire.isupper():
        return base.upper()
    if bancaire[0].isupper():
        return base.capitalize()
    return base


def remplacer(texte: str):
    return MOTIF.subn(lambda m: m.group(1) + m.group(2) + adjectif_financier(m.group(3)), texte)


def fichiers_cibles(racine: Path):
    ignores = {"__pycache__", ".git", ".pytest_cache"}
    for chemin in sorted(racine.rglob("*")):
        if chemin.is_file() and not (ignores & set(chemin.parts)):
            if chemin.suffix == ".py" or chemin.name == "README.md":
                if chemin.name != Path(__file__).name:
                    yield chemin


def main():
    simuler = "--simuler" in sys.argv
    total = 0
    restes = []
    for chemin in fichiers_cibles(Path(".")):
        with open(chemin, encoding="utf-8", newline="") as f:
            texte = f.read()
        nouveau, n = remplacer(texte)
        if n:
            total += n
            print(f"{'(simulation) ' if simuler else ''}{chemin} : {n} remplacement(s)")
            if not simuler:
                with open(chemin, "w", encoding="utf-8", newline="") as f:
                    f.write(nouveau)
        for i, ligne in enumerate(nouveau.splitlines(), start=1):
            if re.search(r"banc", ligne, re.IGNORECASE):
                restes.append(f"  {chemin}:{i}: {ligne.strip()[:110]}")
    print(f"\nTotal : {total} remplacement(s).")
    if restes:
        print("\nOccurrences restantes de « banc… » à examiner à la main :")
        print("\n".join(restes))
    else:
        print("Plus aucune occurrence de « banc… ».")


if __name__ == "__main__":
    main()
