# Rapport de livraison — FraudGuard AI

**Projet :** plateforme de détection de fraude financière et de supervision SOC  
- **Version :** 2.1.0
- **Date :** 3 décembre 2026
- **Dépôt cible :** `https://github.com/yvesperlyngabo/Detection_fraude_bancaire`

---

## 1. Objet et périmètre

FraudGuard AI est une application métier complète destinée à illustrer le fonctionnement d'une
plateforme fintech de détection de fraude :

- supervision des transactions sur quatre canaux, dont un canal bancaire évalué sur des clients
  jamais vus à l'entraînement ;
- scoring par des modèles supervisés réellement entraînés ;
- transformation des scores en alertes priorisées ;
- investigations humaines avec classification finale ;
- registre et surveillance des modèles ;
- journal d'audit inviolable ;
- gestion des incidents de sécurité ;
- gouvernance et paramètres.

Cette version corrige les six limitations fonctionnelles identifiées lors de la revue précédente :
absence d'authentification, pagination plafonnée, exports non filtrés, absence de vues sauvegardées,
absence de recherche globale et import CSV limité. Le détail figure en section 6.

L'application conserve une page d'accueil **publique** qui n'expose aucune donnée métier. Toutes les
pages privées exigent une session authentifiée et sont filtrées par les permissions du rôle.

---

## 2. Réalisation fonctionnelle

### 2.1 Pages livrées

| # | Page | Fonctions principales |
|---:|---|---|
| 1 | Tableau de bord | KPI, performance sur clients jamais vus, entonnoir de détection, activité hebdomadaire, file d'alertes priorisée, évolution quotidienne, répartition des risques, décisions par canal, dernières alertes et activité d'audit. |
| 2 | Transactions | Filtres avancés, recherche, tri, pagination serveur, détail explicable, exports CSV/PDF filtrés, import CSV idempotent et historique des lots. |
| 3 | Détection des fraudes | Scoring manuel par canal, modes client connu / nouveau client, probabilité réelle, jauge logarithmique, niveau et décision, SHAP top 8, signaux contributifs et explication. |
| 4 | Alertes | File priorisée, filtres, tri, pagination serveur, fiche, attribution, notes, historique, vues sauvegardées, exports et création d'investigation. |
| 5 | Investigations | Affectation, notes, statut, classification finale, confirmation, historique, filtres, tri, pagination et exports. |
| 6 | Modèles ML | Cartes par canal, métriques, validation croisée par client 5 × 2, courbe précision-rappel avec seuil ajustable, seuils, intégrité SHA-256, activation contrôlée, candidats expérimentaux. |
| 7 | Surveillance | État des modèles, test KS de dérive, distribution production/référence, contrôle des artefacts. |
| 8 | Utilisateurs | Création de comptes, rôles, activation, MFA, réinitialisation de mot de passe, charge par enquêteur, audit. |
| 9 | Audit | Chaîne SHA-256, vérification, filtres, acteurs, actions et empreintes tronquées. |
| 10 | Incidents | Déclaration, sévérité, statut, responsable, note de suivi, historique et confirmation de clôture. |
| 11 | Paramètres | Profil, apparence, accessibilité, notifications, sécurité (mot de passe, MFA, sessions), gouvernance ML, rétention et export de configuration sans secret. |

Deux pages publiques complètent l'ensemble : **accueil public** (`views/landing.py`) et
**connexion / MFA / enrôlement / réinitialisation** (`views/login.py`).

### 2.2 Identité visuelle

- Thème sombre par défaut et mode clair commutable.
- Palette : `#0B1220`, `#14243A`, `#2563EB`, `#06B6D4`, `#F8FAFC`, `#94A3B8`.
- Niveaux de risque cohérents : `LOW` vert, `MEDIUM` bleu, `HIGH` orange, `CRITICAL` rouge.
- Sidebar avec logo, navigation filtrée par rôle, sélecteur de langue et carte utilisateur.
- Topbar avec recherche globale, période, notifications, thème et profil.
- Cartes, badges, jauges, tableaux et animations légères.
- Adaptation desktop, laptop, tablette et smartphone (grilles fluides, sidebar compacte, tableaux
  défilables).
- Accessibilité : contraste renforcé, réduction des animations, texte agrandi et libellés
  explicites.

### 2.3 Authentification et rôles

- Connexion e-mail / mot de passe avec PBKDF2-HMAC-SHA256 (260 000 itérations, sel aléatoire).
- Sessions serveur à jeton aléatoire, stockées sous forme de hash SHA-256, expiration après 8 heures.
- MFA TOTP conforme RFC 6238, avec protection contre la réutilisation d'un même pas de temps.
- Verrouillage du compte pendant 15 minutes après 5 échecs consécutifs.
- Réinitialisation de mot de passe journalisée et notifiée aux administrateurs.
- Révocation des autres sessions depuis les paramètres de sécurité.

| Rôle | Pages accessibles |
|---|---|
| `admin` | Les 11 pages, dont Utilisateurs et Audit. |
| `analyst` | Dashboard, Transactions, Détection, Alertes, Investigations, Modèles, Surveillance, Incidents, Paramètres. |
| `viewer` | Dashboard, Surveillance, Modèles (lecture), Paramètres. |

Les permissions sont vérifiées côté serveur par `auth.can()` (pages) et `auth.has_perm()`
(actions). La navigation n'est qu'une conséquence du contrôle d'accès, jamais son unique barrière.

---

## 3. Architecture technique

```text
app.py                 Routeur public/privé, session, sidebar/topbar, dispatch des vues
core/auth.py           Authentification, MFA, sessions, rôles, permissions, navigation
core/security.py       PBKDF2, TOTP RFC 6238, jetons de session
core/db.py             SQLite, schéma/migrations, audit chaîné, notifications, settings
core/i18n.py           Traductions FR / EN
core/imports.py        Import CSV robuste par blocs, idempotence, rejets
core/export.py         Exports CSV (UTF-8 BOM) et PDF
core/search.py         Recherche globale multi-entités filtrée par permissions
core/ml.py             Artefacts, scoring, bandes de risque, explications, intégrité
core/seed.py           Jeu de démonstration reproductible, sans CSV bruts
core/services.py       Requêtes paginées, exports, vues sauvegardées, logique métier
ui/theme.py            Thème, composants HTML/CSS, graphiques Plotly
ui/components.py       Pagination, exports, vues sauvegardées, refus d'accès
ui/details.py          Panneau de détail transaction
views/*.py             Landing, login/MFA et 11 pages métier
model/sources.py       Features et splits des 4 sources
model/train_sources.py Entraînement hors runtime
model/artifacts/*.pkl  Modèles sérialisés + échantillon d'aperçu
model/artifacts/*.json Métriques et comparaison des candidats
tests/                 Tests unitaires, intégration et smoke tests Streamlit
legacy/                Anciens scripts conservés pour référence
```

### 3.1 Persistance

- SQLite : `data/fraudguard.db`.
- Surcharge possible avec `FRAUDGUARD_DB`.
- Tables : `users`, `sessions`, `password_resets`, `transactions`, `alerts`, `alert_events`,
  `investigations`, `investigation_notes`, `models`, `audit_logs`, `notifications`, `incidents`,
  `settings`, `saved_views`, `import_batches`.
- Migrations idempotentes : colonnes ajoutées sur base existante (`source_hash`,
  `import_batch_id`, `role_scope`, préférences utilisateur, MFA). L'index unique sur `source_hash`
  est créé après la migration pour rester compatible avec les bases déjà déployées.
- La base et les fichiers WAL/SHM sont exclus de Git et de l'image Docker.

### 3.2 Mode sans données brutes

Le seed ne lit pas `data/raw/`. Il utilise l'échantillon d'aperçu contenu dans chaque artefact,
applique des mutations contrôlées (montant, calendrier, variables) puis exécute le **vrai modèle**
du canal. Les transactions finales sont rescrorées après sélection pour garantir l'alignement entre
lignes, features et scores.

Le jeu de démonstration contient 660 transactions et une trentaine d'alertes, avec des exemples de
tous les niveaux de risque. Il est reproductible (`random_state=42`). Le seed métier complet est
exécuté après la première authentification, afin que la page publique reste instantanée et
n'expose aucune donnée.

---

## 4. Pipelines ML

### 4.1 Données et protocole

| Canal | Source | Split | Modèle retenu |
|---|---|---|---|
| Card Banking | Credit Card Fraud Detection | Temporel 70 / 15 / 15 | XGBoost |
| E-commerce | IEEE Fraud Detection | Train 2019 → validation 2020-06, test 2020-06 → 2020-12 | HistGradientBoosting |
| Mobile Money | PaySim | Temporel par `step` | XGBoost |
| Bank Transaction | Transactions bancaires Sénégal (`Bank_transaction.csv`) | Groupé par client 70 / 15 / 15 — clients de test jamais vus | LightGBM |

- Cible binaire : `1 = fraude`. Pour le canal bancaire, `Target == "Fraude"` → 1 et
  `Normal` / `Suspect` → 0.
- Métrique de sélection : **Average Precision (AUC-PR)**, adaptée au fort déséquilibre.
- Seuils `F1` et `F2` calibrés sur la validation, jamais sur le test.
- Validation croisée répétée 5 × 2 (`StratifiedGroupKFold`) par client pour le canal bancaire,
  stockée dans l'artefact afin d'éviter tout recalcul au runtime.
- Pondération des classes pour les modèles concernés.
- Aucune fuite de label : `isFlaggedFraud` exclu, soldes PaySim exclus.
- Variables e-commerce personnelles non utilisées comme features ; `dob` sert uniquement au calcul
  de l'âge et `cc_num` à un compteur causal.
- Canal bancaire : identifiants client, compte et opération exclus des features ; compteurs calculés
  sur l'historique strictement antérieur.

### 4.2 Résultats de test

| Canal | AUC-PR | Rappel | Précision | F1 | Seuil F1 |
|---|---:|---:|---:|---:|---:|
| Card Banking | 0,764 | 0,731 | 0,864 | 0,792 | 0,872 |
| E-commerce | 0,885 | 0,772 | 0,883 | 0,824 | 0,924 |
| Mobile Money | 0,343 | 0,376 | 0,440 | 0,405 | 0,989 |
| Bank Transaction | 0,111 | 0,176 | 0,077 | 0,107 | 0,0071 |

Le mobile money reste limité par la pauvreté des variables comportementales de PaySim après retrait
des soldes. Ce résultat est conservé tel quel pour rester honnête sur la performance réelle.

Le canal bancaire est évalué sur **17 fraudes seulement** dans le test (808 transactions), ce qui
rend les écarts très incertains. La validation croisée répétée par client fournit une estimation
plus stable (AUC-PR moyenne ≈ 0,24–0,28 selon le modèle) et c'est la référence mise en avant dans
l'écran d'évaluation.

### 4.3 Score de risque

Le score 0-100 est une projection par morceaux du rang percentile de la probabilité interne :

| Score | Niveau | Décision |
|---:|---|---|
| `< 60` | `LOW` | `ACCEPT` |
| `60 – 75` | `MEDIUM` | `REVIEW` |
| `75 – 90` | `HIGH` | `REVIEW` |
| `≥ 90` | `CRITICAL` | `BLOCK` |

La projection garantit la cohérence entre score, niveau et décision. Dans la page Détection, le
niveau affiché est dérivé directement de la probabilité et des seuils (`≥ F1` → `HIGH`, `≥ F2` →
`MEDIUM`, sinon `LOW`), tandis que le score 0-100 reste un **indice relatif au canal**. La
probabilité calibrée est affichée en pourcentage dans une jauge logarithmique ; elle ne constitue
pas une fraude confirmée.

### 4.4 Explicabilité

- Importance globale des variables (native ou permutation pour HistGradientBoosting).
- Écart au comportement de référence du canal.
- Top 5 des signaux contributifs avec poids relatif.
- Attribution SHAP par transaction (`TreeExplainer`, top 5–8) en log-odds, avec repli sur
  l'importance native si `shap` est absent ou le modèle non supporté.
- Explication textuelle adaptée à la décision.
- Aucune décision automatique : l'analyste reste décisionnaire.

### 4.5 Gouvernance des modèles

- Statuts `VALIDATED` et `EXPERIMENTAL`.
- Activation désactivée tant que le modèle n'est pas validé, que l'artefact n'est pas intact ou que
  la confirmation n'est pas cochée.
- Aucun réentraînement automatique et aucune activation automatique.
- Registre : version, métriques, seuils, date, SHA-256, notes.
- Les candidats expérimentaux sont affichés sans artefact activable.

---

## 5. Sécurité, audit et conformité

### 5.1 Authentification et sessions

- Mots de passe : PBKDF2-HMAC-SHA256, sel aléatoire, comparaison à temps constant.
- Politique de mot de passe : 10 caractères minimum, majuscule, minuscule, chiffre et symbole.
- Sessions : jeton aléatoire de 32 octets, hash SHA-256 en base, expiration et révocation.
- TOTP : secret Base32, URI de provisioning, anti-rejeu par mémorisation du dernier pas.
- Aucun mot de passe, secret MFA ou jeton brut n'apparaît dans les journaux ou l'interface.
- Le compte administrateur historique est conservé ; les anciens comptes de démonstration sont
  désactivés et privés de mot de passe utilisable.

### 5.2 Absence de PII

Ne sont **jamais persistés** :

- `cc_num`, `trans_num` ;
- noms, prénoms, adresse, `street`, `zip`, `job` ;
- date de naissance brute (`dob`) ;
- soldes PaySim ;
- secrets, mots de passe, jetons.

Sont persistés :

- features numériques préparées ;
- aperçu strictement non sensible (canal, montant, calendrier, catégorie/marchand public,
  population).

Les artefacts versionnés appliquent la même règle. Leurs échantillons d'aperçu ont été expurgés :
suppression des identifiants de carte et de compte, noms, adresses, professions, dates de naissance
et soldes ; décalage des dates et des coordonnées restantes pour préserver les variables du modèle.
Un test automatisé vérifie l'absence de ces colonnes dans les transactions et les artefacts.

### 5.3 Audit

- Journal en ajout seul.
- Chaîne SHA-256 : chaque entrée référence le hash de la précédente.
- `verify_audit_chain()` recalcule toute la chaîne et localise la première anomalie.
- Aucune fonction de modification ou de suppression dans l'interface.
- Filtrage des mots-clés sensibles dans les détails.
- Actions tracées : connexions, échecs, MFA, changements de mot de passe, décisions, validations,
  imports, activation de modèle, incidents, exports et paramètres.

### 5.4 Incidents et notifications

- Incidents avec sévérité `LOW` → `CRITICAL`, statut `OPEN` → `CLOSED`, responsable et note.
- Confirmation obligatoire pour clôturer un incident.
- Notifications par utilisateur, marquage lu/non lu, niveaux `info`, `warning`, `success`,
  `critical`.

---

## 6. Limitations corrigées

Les six limitations de la revue précédente ont été traitées et couvertes par des tests.

| # | Limitation initiale | Correction livrée | Fichiers principaux |
|---:|---|---|---|
| 1 | Aucune authentification ; rôle choisi dans la sidebar | Authentification serveur, sessions hachées, MFA TOTP obligatoire pour l'admin, verrouillage après 5 échecs, trois rôles et permissions revérifiées côté serveur. | `core/auth.py`, `core/security.py`, `views/login.py`, `app.py` |
| 2 | Pagination plafonnée à 2 000 lignes | Pagination serveur réelle `COUNT` + `LIMIT/OFFSET` sur transactions, alertes et investigations ; calcul de la page avant rendu des widgets. | `core/services.py`, `ui/components.py`, `views/transactions.py`, `views/alerts.py`, `views/investigations.py` |
| 3 | Exports non filtrés ou tronqués | Exports CSV (UTF-8 BOM) et PDF portant sur l'ensemble des lignes filtrées, sans plafond arbitraire, avec journalisation de l'export. | `core/export.py`, `ui/components.py`, pages métier |
| 4 | Absence de vues sauvegardées | Vues personnelles ou partagées par rôle (`role_scope`), rechargement des filtres avant instanciation des widgets, suppression contrôlée par propriétaire ou admin. | `core/services.py`, `core/db.py`, `ui/components.py` |
| 5 | Absence de recherche globale | Recherche multi-entités (transactions, alertes, investigations, utilisateurs, modèles, incidents, audit) filtrée selon les permissions du rôle. | `core/search.py`, `ui/theme.py` |
| 6 | Import CSV limité à 500 lignes | Lecture par blocs, empreinte métier SHA-256, index unique, déduplication intra-fichier et inter-lots, rejets motivés, historique `import_batches`. | `core/imports.py`, `core/db.py`, `views/transactions.py` |

### 6.1 Détails de mise en œuvre

- **Pagination** : `components.page_state()` calcule la page et la taille avant la requête, puis
  `components.pagination()` affiche les contrôles. Le total et les agrégats portent sur l'ensemble
  du filtre, pas sur la page courante.
- **Exports** : `transactions_export_df()`, `alerts_export_df()` et `investigations_export_df()`
  réutilisent exactement les mêmes filtres que l'affichage. L'export est enregistré dans le journal
  d'audit.
- **Vues sauvegardées** : le chargement passe par `components.apply_pending_filters()` pour éviter
  un conflit avec des widgets de filtre déjà instanciés.
- **Recherche globale** : `search.allowed_entities()` applique les permissions avant toute requête ;
  un observateur ne voit ni utilisateurs, ni audit, ni transactions.
- **Import** : chaque ligne reçoit un `source_hash` unique. Un réimport du même fichier produit
  `inserted = 0` et `duplicates = n`. Les lignes invalides sont rejetées avec un motif et ne sont
  jamais persistées.
- **i18n** : toutes les pages métier utilisent `theme.t()` ; les clés FR/EN couvrent navigation,
  authentification, alertes, investigations, utilisateurs, paramètres, exports et vues.

---

## 7. Déploiement

### 7.1 Local

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows
pip install -r requirements.txt
streamlit run app.py
```

Au premier accès, se connecter avec `yvesperlyngabo@fraudguard.local` / `admin`, enrôler le MFA,
puis définir un mot de passe conforme depuis **Paramètres → Sécurité**.

### 7.2 Docker

```bash
docker compose up --build
```

- Image basée sur `python:3.14-slim`.
- `libgomp1` installé pour XGBoost / LightGBM.
- Artefacts copiés, **aucun réentraînement**.
- CSV bruts exclus via `.dockerignore`.
- Base persistée dans le volume `fraudguard_data`.
- Healthcheck sur `/_stcore/health`.

### 7.3 Variables

| Variable | Défaut | Description |
|---|---|---|
| `FRAUDGUARD_DB` | `data/fraudguard.db` | Chemin SQLite. |

---

## 8. Validation réalisée

### 8.1 Tests automatisés

```text
27 passed
```

Couverture :

- features et absence de fuite de label ;
- causalité de l'historique client, y compris le canal bancaire (historique strictement antérieur,
  nouveau client neutre) ;
- split groupé par client et validation croisée 5 × 2 ;
- cohérence des artefacts et métriques ;
- absence de colonnes personnelles dans les échantillons d'aperçu des artefacts ;
- seed, volumes et chaîne d'audit ;
- cohérence score / décision sur l'ensemble des probabilités de test ;
- absence de PII dans les transactions ;
- authentification, MFA TOTP, anti-rejeu et verrouillage après échecs ;
- permissions par rôle et navigation filtrée ;
- authentification obsolète des anciens comptes de démonstration ;
- pagination serveur, exports CSV/PDF, vues sauvegardées et recherche globale ;
- import CSV idempotent, rejets et colonnes manquantes ;
- workflow alerte → investigation → classification ;
- smoke test Streamlit des 11 pages en session administrateur, y compris les nouvelles sections
  d'évaluation et les modes de prédiction.

### 8.2 Validation de l'interface

Le smoke test `streamlit.testing.v1.AppTest` ouvre une session administrateur valide, parcourt les
11 entrées de navigation et vérifie l'absence d'exception sur chaque page. Les menus des rôles
`analyst` et `viewer` sont vérifiés par `auth.nav_items()` (9 et 3 entrées).

### 8.3 Intégrité

- Chaîne d'audit vérifiée : valide.
- Quatre artefacts modèles : SHA-256 conformes.
- Aucun réentraînement au démarrage.
- Aucun fichier brut nécessaire au runtime.

---

## 9. Livraison

### 9.1 Contenu versionné

- code de l'application (`app.py`, `core/`, `ui/`, `views/`) ;
- pipelines et artefacts (`model/`) ;
- tests (`tests/`) ;
- Docker (`Dockerfile`, `docker-compose.yml`) ;
- configuration Streamlit ;
- documentation (`README.md`, ce rapport) ;
- scripts historiques (`legacy/`).

### 9.2 Contenu exclu

- `data/raw/` (~1,1 Go) ;
- base SQLite locale ;
- cache Python ;
- secrets Streamlit ;
- anciens fichiers binaires du pipeline 3 classes.

### 9.3 Dépôt GitHub

Dépôt cible : `https://github.com/yvesperlyngabo/Detection_fraude_bancaire`.  
La branche de travail est `extension`. Le push final dépend des identifiants GitHub disponibles sur
la machine d'exécution.

---

## 10. Limites restantes et pistes d'amélioration

1. **Mobile money** : ajouter des variables de vélocité par client et des fenêtres glissantes.
2. **MFA** : TOTP uniquement ; envisager SSO/OIDC et WebAuthn pour un déploiement d'entreprise.
3. **E-mails** : la réinitialisation de mot de passe est journalisée et notifiée dans
   l'application ; aucun fournisseur SMTP n'est branché.
4. **Base de données** : migrer SQLite vers PostgreSQL pour un déploiement multi-instance.
5. **MLOps** : planifier un réentraînement manuel revu et validé, avec un suivi de drift plus riche.
6. **Canal bancaire** : 198 fraudes seulement, dont 17 dans le test ; enrichir l'historique
   (vélocité, marchand, appareil) et collecter davantage de labels avant d'industrialiser.
7. **Connecteurs** : ingestion temps réel via API/Kafka à la place de l'import CSV.
8. **Observabilité** : métriques Prometheus, logs centralisés et alerting SOC.

---

## 11. Conclusion

FraudGuard AI fournit une base complète, cohérente et démontrable pour un projet de détection de
fraude financière : quatre modèles réels, une expérience métier aboutie, une authentification solide
avec MFA, une gouvernance ML visible, un audit inviolable, des exports maîtrisés, une recherche
globale et un import CSV idempotent. Les six limitations de la revue précédente sont corrigées et
couvertes par la suite de tests.
