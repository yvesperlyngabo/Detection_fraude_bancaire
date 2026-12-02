# Rapport de livraison — FraudGuard AI

**Projet :** plateforme de détection de fraude financière et de supervision SOC  
**Version :** 1.0.0  
**Date :** 2 décembre 2026  
**Dépôt cible :** `https://github.com/yvesperlyngabo/Detection_fraude_bancaire`

---

## 1. Objet et périmètre

La démonstration Streamlit initiale a été remplacée par une application métier complète,
**FraudGuard AI**, destinée à illustrer le fonctionnement d'une plateforme fintech de détection de
fraude :

- supervision des transactions sur trois canaux ;
- scoring par des modèles supervisés réellement entraînés ;
- transformation des scores en alertes priorisées ;
- investigations humaines avec classification finale ;
- registre et surveillance des modèles ;
- journal d'audit inviolable ;
- gestion des incidents de sécurité ;
- gouvernance et paramètres.

L'application est **volontairement sans authentification** : aucun écran de connexion, aucun mot de
passe, aucun MFA. Le rôle courant est un **profil de démonstration** choisi dans la barre latérale,
mais les permissions de navigation restent appliquées pour montrer la séparation des
responsabilités.

---

## 2. Réalisation fonctionnelle

### 2.1 Pages livrées

| # | Page | Fonctions principales |
|---:|---|---|
| 1 | Tableau de bord | KPI, évolution quotidienne, répartition des risques, décisions par canal, dernières alertes, activité d'audit. |
| 2 | Transactions | Filtres avancés, recherche, sélection d'une ligne, analyse explicable, import CSV validé. |
| 3 | Détection des fraudes | Scoring manuel par canal, jauge, niveau, décision, signaux contributifs et explication. |
| 4 | Alertes | File priorisée, fiche, attribution/réattribution, notes, historique, création d'investigation. |
| 5 | Investigations | Affectation, notes, statut, classification finale, confirmation, historique complet. |
| 6 | Modèles ML | Cartes par canal, métriques, seuils, intégrité SHA-256, activation contrôlée, candidats expérimentaux. |
| 7 | Surveillance | État des modèles, test KS de dérive, distribution production/référence, contrôle des artefacts. |
| 8 | Utilisateurs | Annuaire de démonstration, rôles, activation, charge par enquêteur, actions d'administration. |
| 9 | Audit | Chaîne SHA-256, vérification, filtres, acteurs, actions et empreintes tronquées. |
| 10 | Incidents | Déclaration, sévérité, statut, responsable, note de suivi, historique et confirmation de clôture. |
| 11 | Paramètres | Profil, thème, notifications, gouvernance ML, rétention, export de configuration sans secret. |

### 2.2 Identité visuelle

- Thème sombre par défaut et mode clair commutable.
- Palette : `#0B1220`, `#14243A`, `#2563EB`, `#06B6D4`, `#F8FAFC`, `#94A3B8`.
- Niveaux de risque cohérents : `LOW` vert, `MEDIUM` bleu, `HIGH` orange, `CRITICAL` rouge.
- Sidebar fixe avec logo, navigation filtrée par rôle et sélecteur de rôle.
- Topbar avec recherche globale, période, notifications, état système, thème et profil.
- Cartes, badges, jauges, tableaux et animations légères.
- Adaptation desktop, laptop, tablette et smartphone (grilles fluides, sidebar compacte, tableaux
  défilables).

### 2.3 Rôles de démonstration

| Rôle | Pages accessibles |
|---|---|
| `admin` | Les 11 pages, dont Utilisateurs. |
| `analyst` | Dashboard, Transactions, Détection, Alertes, Investigations, Modèles, Surveillance, Incidents, Paramètres. |
| `investigator` | Dashboard, Transactions, Alertes, Investigations, Surveillance, Incidents, Paramètres. |
| `auditor` | Dashboard, Transactions, Modèles, Surveillance, Audit, Incidents, Paramètres. |
| `viewer` | Dashboard, Transactions, Modèles, Surveillance, Paramètres. |

Les changements de rôle sont journalisés (`ROLE_SWITCHED`). La page Utilisateurs est réservée à
l'administrateur.

---

## 3. Architecture technique

```text
app.py                 Routeur Streamlit, configuration, sidebar/topbar, dispatch des vues
core/auth.py           Annuaire, rôles, permissions, navigation
core/db.py             SQLite, schéma, audit chaîné, notifications, settings
core/ml.py             Artefacts, scoring, bandes de risque, explications, intégrité
core/seed.py           Jeu de démonstration reproductible, sans CSV bruts
core/services.py       CRUD et logique métier
ui/theme.py            Thème, composants HTML/CSS, graphiques Plotly
ui/details.py          Panneau de détail transaction
views/*.py             11 pages métier
model/sources.py       Features et splits des 3 sources
model/train_sources.py Entraînement hors runtime
model/artifacts/*.pkl  Modèles sérialisés + échantillon d'aperçu
model/artifacts/*.json Métriques et comparaison des candidats
tests/                 Tests unitaires, intégration et smoke tests Streamlit
legacy/                Anciens scripts conservés pour référence
```

### 3.1 Persistance

- SQLite : `data/fraudguard.db`.
- Surcharge possible avec `FRAUDGUARD_DB`.
- Tables : `users`, `transactions`, `alerts`, `alert_events`, `investigations`,
  `investigation_notes`, `models`, `audit_logs`, `notifications`, `incidents`, `settings`.
- Initialisation et seed automatiques au premier lancement.
- La base et les fichiers WAL/SHM sont exclus de Git et de l'image Docker.

### 3.2 Mode sans données brutes

Le seed ne lit pas `data/raw/`. Il utilise l'échantillon d'aperçu contenu dans chaque artefact,
applique des mutations contrôlées (montant, calendrier, variables) puis exécute le **vrai modèle**
du canal. Les transactions finales sont rescrorées après sélection pour garantir l'alignement entre
lignes, features et scores.

Le jeu de démonstration contient 660 transactions, 78 alertes et 10 investigations, avec des
exemples de tous les niveaux de risque. Il est reproductible (`random_state=42`).

---

## 4. Pipelines ML

### 4.1 Données et protocole

| Canal | Source | Split | Modèle retenu |
|---|---|---|---|
| Card Banking | Credit Card Fraud Detection | Temporel 70 / 15 / 15 | XGBoost |
| E-commerce | IEEE Fraud Detection | Train 2019 → validation 2020-06, test 2020-06 → 2020-12 | HistGradientBoosting |
| Mobile Money | PaySim | Temporel par `step` | XGBoost |

- Cible binaire : `1 = fraude`.
- Métrique de sélection : **Average Precision (AUC-PR)**, adaptée au fort déséquilibre.
- Seuils `F1` et `F2` calibrés sur la validation, jamais sur le test.
- Pondération des classes pour les modèles concernés.
- Aucune fuite de label : `isFlaggedFraud` exclu, soldes PaySim exclus.
- Variables e-commerce personnelles non utilisées comme features ; `dob` sert uniquement au calcul
  de l'âge et `cc_num` à un compteur causal.

### 4.2 Résultats de test

| Canal | AUC-PR | Rappel | Précision | F1 | Seuil F1 |
|---|---:|---:|---:|---:|---:|
| Card Banking | 0,764 | 0,731 | 0,864 | 0,792 | 0,872 |
| E-commerce | 0,885 | 0,772 | 0,883 | 0,824 | 0,924 |
| Mobile Money | 0,343 | 0,376 | 0,440 | 0,405 | 0,989 |

Le mobile money reste limité par la pauvreté des variables comportementales de PaySim après retrait
des soldes. Ce résultat est conservé tel quel pour rester honnête sur la performance réelle.

### 4.3 Score de risque

Le score 0-100 est une projection par morceaux du rang percentile de la probabilité interne :

| Score | Niveau | Décision |
|---:|---|---|
| `< 60` | `LOW` | `ACCEPT` |
| `60 – 75` | `MEDIUM` | `REVIEW` |
| `75 – 90` | `HIGH` | `REVIEW` |
| `≥ 90` | `CRITICAL` | `BLOCK` |

La projection garantit la cohérence :

- score `< 60` ⇔ `ACCEPT` ;
- score `60–90` ⇔ `REVIEW` ;
- score `≥ 90` ⇔ `BLOCK`.

L'interface rappelle explicitement que le score est un **indice relatif au canal**, pas une
probabilité de fraude.

### 4.4 Explicabilité

- Importance globale des variables (native ou permutation pour HistGradientBoosting).
- Écart au comportement de référence du canal.
- Top 5 des signaux contributifs avec poids relatif.
- Explication textuelle adaptée à la décision.
- Aucune décision automatique : l'analyste reste décisionnaire.

### 4.5 Gouvernance des modèles

- Statuts `VALIDATED` et `EXPERIMENTAL`.
- Activation désactivée tant que le modèle n'est pas validé, que l'artefact n'est pas intact ou que
  la confirmation n'est pas cochée.
- Aucun réentraînement automatique.
- Aucune activation automatique.
- Registre : version, métriques, seuils, date, SHA-256, notes.
- Les candidats expérimentaux sont affichés sans artefact activable ; aucun faux modèle n'est créé.

---

## 5. Sécurité, audit et conformité

### 5.1 Absence de PII

Ne sont **jamais persistés** :

- `cc_num`, `trans_num` ;
- noms, prénoms, adresse, `street`, `zip`, `job` ;
- date de naissance brute (`dob`) ;
- soldes PaySim ;
- secrets, mots de passe, jetons.

Sont persistés :

- features numériques préparées ;
- aperçu strictement non sensible (canal, montant, calendrier, catégorie/marchand public, population).

Les artefacts versionnés appliquent la même règle. Leurs échantillons d'aperçu ont été expurgés :
suppression des identifiants de carte et de compte, noms, adresses, professions, dates de naissance
et soldes ; décalage des dates et des coordonnées restantes pour préserver les variables du modèle.
Un test automatisé vérifie l'absence de ces colonnes dans `model/artifacts/*.pkl`.

### 5.2 Audit

- Journal en ajout seul.
- Chaîne SHA-256 : chaque entrée référence le hash de la précédente.
- `verify_audit_chain()` recalcule toute la chaîne et localise la première anomalie.
- Aucune fonction de modification ou de suppression dans l'interface.
- Filtrage des mots-clés sensibles dans les détails.
- Actions tracées : connexions de démonstration, changements de rôle, décisions, validations,
  imports, activation de modèle, incidents, paramètres.

### 5.3 Incidents et notifications

- Incidents avec sévérité `LOW` → `CRITICAL`, statut `OPEN` → `CLOSED`, responsable et note.
- Confirmation obligatoire pour clôturer un incident.
- Notifications par utilisateur, marquage lu/non lu, niveaux `info`, `warning`, `success`,
  `critical`.

---

## 6. Déploiement

### 6.1 Local

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows
pip install -r requirements.txt
streamlit run app.py
```

### 6.2 Docker

```bash
docker compose up --build
```

- Image basée sur `python:3.14-slim`.
- `libgomp1` installé pour XGBoost / LightGBM.
- Artefacts copiés, **aucun réentraînement**.
- CSV bruts exclus via `.dockerignore`.
- Base persistée dans le volume `fraudguard_data`.
- Healthcheck sur `/_stcore/health`.

### 6.3 Variables

| Variable | Défaut | Description |
|---|---|---|
| `FRAUDGUARD_DB` | `data/fraudguard.db` | Chemin SQLite. |

---

## 7. Validation réalisée

### 7.1 Tests automatisés

```text
15 passed
```

Couverture :

- features et absence de fuite de label ;
- causalité de l'historique client ;
- cohérence des artefacts et métriques ;
- absence de colonnes personnelles dans les échantillons d'aperçu des artefacts ;
- seed, volumes et chaîne d'audit ;
- cohérence score / décision sur l'ensemble des probabilités de test ;
- absence de PII dans les transactions ;
- permissions par rôle ;
- workflow alerte → investigation → classification ;
- smoke test Streamlit des 11 pages.

### 7.2 Validation manuelle des rôles

Les 11 pages ont été parcourues via `streamlit.testing.v1.AppTest` sous les 5 rôles :

| Rôle | Pages visitées | Exceptions |
|---|---:|---:|
| Administrateur | 11 | 0 |
| Analyste fraude | 9 | 0 |
| Investigateur | 7 | 0 |
| Auditeur | 7 | 0 |
| Observateur | 5 | 0 |

Total : **39 rendus de page sans exception**.

### 7.3 Intégrité

- Chaîne d'audit vérifiée : valide.
- Trois artefacts modèles : SHA-256 conformes.
- Aucun réentraînement au démarrage.
- Aucun fichier brut nécessaire au runtime.

### 7.4 Validation Docker

- `docker compose build` : réussi.
- Image `fraudguard-ai:latest` : construite sans réentraînement.
- Conteneur démarré : état `healthy`.
- `/_stcore/health` : réponse `ok`.
- Seed exécuté dans le conteneur : 660 transactions, 78 alertes, audit valide.
- Les trois artefacts sont chargés avec succès sous Python 3.14 dans l'image.

---

## 8. Livraison

### 8.1 Contenu versionné

- code de l'application (`app.py`, `core/`, `ui/`, `views/`) ;
- pipelines et artefacts (`model/`) ;
- tests (`tests/`) ;
- Docker (`Dockerfile`, `docker-compose.yml`) ;
- configuration Streamlit ;
- documentation (`README.md`, ce rapport) ;
- scripts historiques (`legacy/`).

### 8.2 Contenu exclu

- `data/raw/` (~1,1 Go) ;
- base SQLite locale ;
- cache Python ;
- secrets Streamlit ;
- anciens fichiers binaires du pipeline 3 classes.

### 8.3 Dépôt GitHub

Dépôt cible : `https://github.com/yvesperlyngabo/Detection_fraude_bancaire`.  
La branche de travail est `extension`. Le push final dépend des identifiants GitHub disponibles sur
la machine d'exécution.

---

## 9. Limites et pistes d'amélioration

1. **Mobile money** : ajouter des variables de vélocité par client et des fenêtres glissantes.
2. **Authentification réelle** : l'absence de connexion est volontaire pour la démo ; une mise en
   production exigerait SSO, RBAC serveur et MFA — hors périmètre de cette version.
3. **Base de données** : migrer SQLite vers PostgreSQL pour un déploiement multi-instance.
4. **MLOps** : planifier un réentraînement manuel revu et validé, avec suivi de drift plus riche.
5. **Explicabilité** : ajouter SHAP par transaction pour une attribution encore plus précise.
6. **Connecteurs** : ingestion temps réel via API/Kafka à la place de l'import CSV.
7. **Observabilité** : métriques Prometheus, logs centralisés et alerting SOC.

---

## 10. Conclusion

FraudGuard AI fournit une base complète, cohérente et démontrable pour un projet de détection de
fraude financière : trois modèles réels, une expérience métier aboutie, une gouvernance ML visible,
un audit inviolable et un déploiement Docker reproductible. L'application respecte le choix explicite
d'une démonstration **sans authentification**, tout en montrant comment les rôles et permissions
structurent l'organisation d'un SOC financier.
