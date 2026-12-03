# 🛡️ FraudGuard AI

**Plateforme de détection de fraude financière et de supervision des risques** pour équipes
fintech et centres opérationnels de sécurité (SOC).

FraudGuard AI réunit quatre moteurs supervisés — **Card Banking**, **Mobile Money**,
**E-commerce Payment** et **Bank Transaction** — dans une interface sombre/clair au style fintech.
Les transactions sont scorées, expliquées, transformées en alertes puis suivies jusqu'à
l'investigation.

> **Principe clé :** le score affiché (0-100) est un **indice de risque relatif au canal** ; la
> probabilité calibrée du modèle est affichée séparément dans la page Détection. Une fraude n'est
> déclarée confirmée qu'après une investigation humaine.

---

## ✨ Fonctionnalités

- **Authentification serveur** : connexion e-mail / mot de passe, sessions à jeton haché,
  verrouillage après 5 échecs et **MFA TOTP obligatoire** pour les administrateurs.
- **Trois rôles réels** (`admin`, `analyst`, `viewer`) : menus filtrés et permissions revérifiées
  côté serveur à chaque rendu, jamais uniquement masquées dans l'interface.
- **11 pages métier** : tableau de bord, transactions, détection, alertes, investigations, modèles
  ML, surveillance, utilisateurs, audit, incidents et paramètres.
- **4 pipelines ML dédiés** avec split temporel ou groupé par client, seuils calibrés sur validation
  et artefacts versionnés.
- **Performance sur clients jamais vus** : cartes AUC-PR / rappel / précision / F1, entonnoir
  transactions → alertes → fraudes retrouvées, activité hebdomadaire et file d'alertes priorisée.
- **Évaluation par client** : validation croisée répétée 5 × 2 (`StratifiedGroupKFold`), tableau
  moyenne ± écart-type, barres d'erreur et courbe précision-rappel avec seuil ajustable.
- **Scoring explicable** : jauge adaptée aux faibles probabilités, niveau de risque, recommandation,
  signaux contributifs, SHAP (`TreeExplainer`) et explication en langage clair.
- **Modes de prédiction** : client connu (historique strictement antérieur) ou nouveau client
  (variables d'historique neutralisées, comportement documenté dans l'interface).
- **Pagination serveur réelle** (`COUNT` + `LIMIT/OFFSET`) sur les transactions, alertes et
  investigations, sans plafond arbitraire de 2 000 lignes.
- **Exports CSV et PDF filtrés** portant sur l'ensemble du jeu de résultats, pas seulement sur la
  page affichée.
- **Vues sauvegardées** personnelles ou partagées par rôle, avec rechargement des filtres.
- **Recherche globale multi-entités** (transactions, alertes, investigations, utilisateurs,
  modèles, incidents, audit) filtrée selon les permissions du rôle.
- **Import CSV robuste** par blocs, idempotent grâce à une empreinte SHA-256, avec déduplication,
  rejets détaillés et historique des lots — sans limite de 500 lignes.
- **File d'alertes priorisée** avec attribution, réattribution, notes et confirmation des actions
  sensibles.
- **Investigations** avec classification finale `PENDING`, `CONFIRMED_FRAUD`, `FALSE_POSITIVE` ou
  `INCONCLUSIVE`, notes et historique complet.
- **Registre de modèles** : version, statut `VALIDATED` / `EXPERIMENTAL`, ROC-AUC, Average
  Precision, précision, rappel, F1, seuils et empreinte SHA-256.
- **Surveillance** : dérive des scores (test KS), intégrité des artefacts et alertes de gouvernance.
- **Audit immuable** : journal en chaîne de hachés SHA-256, vérification d'intégrité, aucun secret
  ni donnée personnelle brute.
- **i18n FR / EN**, thème sombre par défaut + clair, préférences d'accessibilité (contraste,
  animations réduites, texte agrandi).
- **Persistance SQLite** automatique, **Docker** prêt à l'emploi et **tests** de la plateforme.
- **Responsive** desktop, laptop, tablette et smartphone : sidebar compacte, cartes empilées,
  tableaux défilables et animations légères.

---

## 🧭 Pages de la plateforme

| Page | Contenu principal |
|---|---|
| **Tableau de bord** | Volume de transactions, fraudes confirmées, alertes ouvertes, performance sur clients jamais vus, entonnoir de détection, activité hebdomadaire, file d'alertes priorisée, répartition des risques et activité d'audit. |
| **Transactions** | Filtres avancés (canal, risque, décision, montant, recherche), pagination serveur, détail explicable, exports CSV/PDF filtrés et import CSV idempotent. |
| **Détection des fraudes** | Scoring manuel par canal, modes client connu / nouveau client, probabilité réelle, jauge log, niveau et recommandation, SHAP top 8 et signaux. |
| **Alertes** | Priorités `CRITICAL` / `HIGH` / `MEDIUM` / `LOW`, filtres, tri, pagination, fiches, attribution, notes, historique, vues sauvegardées et création d'investigation. |
| **Investigations** | Affectation, notes, classification finale, confirmation obligatoire, historique, filtres, tri et exports. |
| **Modèles ML** | Cartes par canal, métriques de test, validation croisée par client (5 × 2), courbe précision-rappel avec curseur de seuil, intégrité SHA-256, activation contrôlée et candidats expérimentaux non déployés. |
| **Surveillance** | État par canal, dérive, distribution production/référence et vérification globale des artefacts. |
| **Utilisateurs** | Création de comptes, rôles, activation, MFA, réinitialisation de mot de passe, charge par enquêteur et audit. |
| **Audit** | Journal chaîné, filtres, vérification d'intégrité, acteurs et actions sensibles. |
| **Incidents** | Déclaration, sévérité, statut, responsable, note de suivi et historique. |
| **Paramètres** | Profil, apparence, accessibilité, notifications, sécurité (mot de passe, MFA, sessions), gouvernance ML et export de configuration sans secret. |

---

## 🔐 Authentification et rôles

L'application est protégée par une authentification serveur. Les sessions sont stockées sous forme
de jeton haché ; aucun mot de passe, secret TOTP ou jeton brut n'est journalisé.

- Seul le compte administrateur historique est créé au premier démarrage :
  `yvesperlyngabo@fraudguard.local`.
- Au premier accès, la connexion impose l'enrôlement MFA (TOTP) tant qu'aucun secret n'est
  configuré. L'application invite ensuite à changer le mot de passe initial depuis
  **Paramètres → Sécurité**.
- Les comptes analyste et observateur sont créés par un administrateur depuis la page
  **Utilisateurs** ; aucun compte de démonstration n'est provisionné automatiquement.
- Après 5 échecs consécutifs, le compte est verrouillé pendant 15 minutes.
- La demande de réinitialisation de mot de passe est journalisée et notifiée aux administrateurs ;
  aucun fournisseur SMTP n'est configuré dans cette version.
- Le changement de mot de passe et la révocation des autres sessions sont disponibles dans
  **Paramètres → Sécurité**.

| Rôle | Périmètre principal |
|---|---|
| `admin` | Les 11 pages, activation des modèles, gestion des comptes, audit, incidents, gouvernance. |
| `analyst` | Transactions, détection, alertes, investigations, modèles, surveillance, incidents, paramètres personnels. |
| `viewer` | Tableau de bord, surveillance, modèles en lecture, paramètres personnels. |

Les permissions sont appliquées par le routeur et la navigation est filtrée par rôle. Les actions
sensibles (activation de modèle, clôture d'incident, révocation de sessions, exports) demandent une
confirmation explicite et sont enregistrées dans le journal d'audit.

---

## 🧠 Modèles et scoring

### Un modèle par canal

| Canal | Jeu d'entraînement | Modèle retenu | Split |
|---|---|---|---|
| `card_banking` | Credit Card Fraud Detection | XGBoost | Temporel 70 / 15 / 15 |
| `ecommerce` | IEEE / Fraud Detection e-commerce | HistGradientBoosting | Train 2019 → validation 2020-06, test 2020-06 → 2020-12 |
| `mobile_money` | PaySim (sans soldes ni `isFlaggedFraud`) | XGBoost | Temporel par `step` |
| `bank_transaction` | Transactions bancaires Sénégal (`Bank_transaction.csv`) | LightGBM | Groupé par client 70 / 15 / 15 — clients de test jamais vus |

Les artefacts entraînés sont versionnés dans `model/artifacts/`. **Aucun réentraînement n'a lieu au
démarrage de l'application ni dans l'image Docker.**

### Résultats de référence (jeu de test)

| Canal | Modèle | AUC-PR | Rappel | Précision | F1 |
|---|---|---:|---:|---:|---:|
| Card Banking | XGBoost | 0,764 | 0,731 | 0,864 | 0,792 |
| E-commerce | HistGradientBoosting | 0,885 | 0,772 | 0,883 | 0,824 |
| Mobile Money | XGBoost (sans soldes) | 0,343 | 0,376 | 0,440 | 0,405 |
| Bank Transaction | LightGBM | 0,111 | 0,176 | 0,077 | 0,107 |

> Le canal `bank_transaction` est évalué sur des **clients jamais vus** (split groupé) avec
> seulement 17 fraudes dans le test : les écarts sont donc incertains. La validation croisée
> répétée par client (5 × 2) fournit une estimation plus stable de l'AUC-PR (≈ 0,24–0,28 selon
> le modèle) et reste la référence affichée dans l'écran d'évaluation.

La performance plus faible du mobile money est attendue : PaySim contient peu de variables
comportementales une fois les soldes retirés. Le modèle reste volontairement réaliste.

### Échelle de risque et décisions

Le score 0-100 est une projection par morceaux du rang percentile de la probabilité interne. Cette
projection conserve la décision opérationnelle tout en évitant que les seuils ne soient écrasés dans
les derniers centièmes de la distribution.

| Score | Niveau | Décision recommandée |
|---:|---|---|
| `< 60` | `LOW` | `ACCEPT` |
| `60 – 75` | `MEDIUM` | `REVIEW` |
| `75 – 90` | `HIGH` | `REVIEW` |
| `≥ 90` | `CRITICAL` | `BLOCK` |

- Les seuils `F1` et `F2` sont calibrés **sur la validation**, jamais sur le test.
- Dans la page **Détection**, le badge de risque est dérivé directement de la probabilité et des
  seuils : `≥ F1` → `HIGH`, `≥ F2` → `MEDIUM`, sinon `LOW`. Le score 0-100 et la décision
  `ACCEPT` / `REVIEW` / `BLOCK` restent calculés par bandes de percentile, ce qui garantit leur
  cohérence sur tous les canaux.
- La probabilité calibrée est affichée en pourcentage dans la jauge (échelle logarithmique, adaptée
  aux faibles probabilités) et conservée pour l'audit. Elle reste une estimation du modèle.
- Une recommandation `BLOCK` **n'est pas** une fraude confirmée : seule une investigation clôturée
  avec `CONFIRMED_FRAUD` fait foi.

### Gouvernance

- Aucune activation automatique et aucun réentraînement automatique.
- Un modèle ne peut être activé que s'il est `VALIDATED`, si son artefact est intact et si
  l'administrateur coche explicitement la confirmation.
- Les candidats expérimentaux sont affichés à titre informatif ; ils ne disposent d'aucun artefact
  activable.
- Le registre conserve la version, les métriques, les seuils, la date et l'empreinte SHA-256.

---

## 🔒 Données et confidentialité

FraudGuard AI **ne stocke aucune donnée personnelle brute** :

- pas de numéro de carte (`cc_num`), nom, adresse, date de naissance (`dob`) ou identifiant de
  transaction bancaire personnel dans la base ;
- seules les **features préparées** et un **aperçu non sensible** sont persistés ;
- les identifiants affichés sont des identifiants techniques (`TX-BNK-000001`, etc.) ;
- les échantillons d'aperçu embarqués dans les artefacts sont **expurgés** : identifiants de carte
  et de compte, noms, adresses, professions, dates de naissance et soldes sont supprimés ; les
  dates et coordonnées restantes sont décalées de façon à préserver les variables du modèle ;
- les secrets, mots de passe et jetons sont filtrés du journal d'audit ;
- les données brutes (`data/raw/`, ~1,1 Go) ne sont **jamais versionnées** ni copiées dans l'image
  Docker.

Le journal d'audit est une chaîne de hachés : chaque entrée contient le hash de la précédente. Toute
modification ou suppression locale est donc détectable via `verify_audit_chain()`.

---

## 📁 Structure

```
.
├── app.py                     # Routeur public/privé, session, sidebar, topbar, RBAC
├── core/
│   ├── auth.py                # Authentification, MFA, sessions, rôles et permissions
│   ├── security.py            # PBKDF2, TOTP RFC 6238, jetons de session
│   ├── db.py                  # SQLite, schéma/migrations, audit chaîné SHA-256
│   ├── i18n.py                # Traductions FR / EN
│   ├── imports.py             # Import CSV idempotent par blocs
│   ├── export.py              # Exports CSV (UTF-8 BOM) et PDF
│   ├── search.py              # Recherche globale multi-entités filtrée
│   ├── ml.py                  # Chargement des artefacts, scoring, seuils, explications
│   ├── seed.py                # Jeu de démonstration généré depuis les artefacts
│   └── services.py            # Requêtes paginées, exports, vues sauvegardées, métier
├── ui/
│   ├── theme.py               # Thème dark/light, composants, sidebar, topbar, graphiques
│   ├── components.py          # Pagination, exports, vues sauvegardées, refus d'accès
│   └── details.py             # Panneau de détail d'une transaction
├── views/                     # Landing, login/MFA et 11 pages métier
├── model/
│   ├── sources.py             # Features et splits des 4 sources
│   ├── train_sources.py       # Entraînement et évaluation (hors runtime)
│   └── artifacts/             # Modèles sérialisés + résumés JSON (versionnés)
├── tests/
│   ├── test_sources.py        # Features, causalité, artefacts
│   └── test_platform.py       # Auth/MFA, RBAC, pagination, exports, import, smoke tests
├── legacy/                    # Anciens scripts conservés pour référence
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .streamlit/config.toml
```

---

## 🚀 Démarrage local

### Prérequis

- Python 3.14 (ou version compatible avec les dépendances épinglées)
- pip

### Installation

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur **http://localhost:8501**. La base `data/fraudguard.db` est créée et
initialisée automatiquement au premier lancement.

Au premier accès, connectez-vous avec le compte administrateur
`yvesperlyngabo@fraudguard.local` / `admin`. L'application impose alors l'enrôlement MFA, puis
invite à définir un mot de passe conforme à la politique (10 caractères minimum, majuscule,
minuscule, chiffre et symbole) depuis **Paramètres → Sécurité**.

### Variables d'environnement

| Variable | Valeur par défaut | Rôle |
|---|---|---|
| `FRAUDGUARD_DB` | `data/fraudguard.db` | Emplacement de la base SQLite. |

---

## 🐳 Docker

L'image embarque le code et les modèles **déjà entraînés**. Les CSV bruts sont exclus et aucun
réentraînement n'est exécuté.

```bash
docker compose up --build
```

ou :

```bash
docker build -t fraudguard-ai .
docker run --rm -p 8501:8501 -v fraudguard_data:/app/data fraudguard-ai
```

Application : **http://localhost:8501**.

La base est conservée dans le volume Docker `fraudguard_data`.

---

## 🔁 Réentraînement (optionnel, hors runtime)

Le réentraînement nécessite les jeux bruts dans `data/raw/` :

```
data/raw/card_banking/creditcard.csv
data/raw/ecommerce/fraudTrain.csv
data/raw/ecommerce/fraudTest.csv
data/raw/mobile_money/paysim dataset.csv
data/raw/bank_transaction/Bank_transaction.csv
```

Puis :

```bash
python model/train_sources.py
# ou un seul canal
python model/train_sources.py --source card_banking
python model/train_sources.py --source bank_transaction
```

Le script sélectionne le meilleur candidat sur l'AUC-PR de validation, calibre les seuils F1/F2 sur
la validation, évalue sur le test et réécrit `model/artifacts/<canal>.pkl` et `.json`. Pour
`bank_transaction`, il calcule en plus une validation croisée répétée 5 × 2 par client et conserve
les résultats dans l'artefact (pas de recalcul au rerun de l'application).

---

## 🧪 Tests

```bash
python -m pytest -q
```

La suite couvre :

- les features des quatre sources, l'absence de fuite de label et la causalité de l'historique ;
- la cohérence des artefacts et des métriques ;
- la persistance SQLite, l'intégrité de l'audit et l'absence de PII ;
- l'authentification, le MFA TOTP, le verrouillage et les permissions par rôle ;
- la pagination serveur, les exports CSV/PDF, les vues sauvegardées et la recherche globale ;
- l'import CSV idempotent et le rejet des lignes invalides ;
- le rendu des 11 pages Streamlit (smoke test `AppTest`).

Validation locale de référence : **24 tests réussis**.

---

## ⚠️ Limites connues

- PaySim reste un jeu simulé : la performance mobile money (AUC-PR ≈ 0,34) est un plancher réaliste,
  pas une promesse de production.
- Le MFA repose sur TOTP ; aucune intégration SSO / WebAuthn n'est fournie.
- La réinitialisation de mot de passe enregistre une demande et notifie les administrateurs dans
  l'application ; aucun envoi d'e-mail SMTP n'est branché.
- La base SQLite convient à une démo mono-instance ; une production multi-utilisateurs nécessiterait
  PostgreSQL et une gestion de concurrence adaptée.
- La dérive est détectée par test KS ; aucun réentraînement automatique n'est déclenché.

---

## 📌 Remarques

- Les anciens scripts du pipeline 3 classes et de l'ancienne interface sont conservés dans
  `legacy/` pour référence.
- Les données brutes ne font pas partie du dépôt. Le clone GitHub fonctionne donc immédiatement avec
  les artefacts versionnés.
- Dépôt : `https://github.com/yvesperlyngabo/Detection_fraude_bancaire`
