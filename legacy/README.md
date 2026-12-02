# Scripts historiques (obsolètes)

Ces fichiers proviennent de l'ancien pipeline **3 classes** (`Normal` / `Suspect` / `Fraude`)
et de l'ancienne interface multi-sources. Ils ne sont plus utilisés par l'application, les tests
ni l'image Docker :

- `dashboard.py` : ancienne version de la page Dashboard ;
- `evaluate_paysim.py` : première exploration PaySim, remplacée par `model/sources.py`
  (qui exclut les soldes et `isFlaggedFraud`) et `model/train_sources.py` ;
- `appliquer_correctifs_app.py` et `renommer_financier.py` : scripts de migration ponctuels ;
- `ancienne_ui/` : ancienne interface Streamlit (`modules/` et `utils/`), remplacée par
  `ui/` et `views/` ;
- `ancien_modele/` : ancien pipeline binaire 3 classes (`preprocessing.py`, `train_model.py`,
  `evaluate_cv.py`), remplacé par `model/sources.py` et `model/train_sources.py`.

Ils sont conservés uniquement pour référence et peuvent être supprimés sans impact sur
FraudGuard AI.
