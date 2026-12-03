"""Tests des adaptateurs de sources et de la cohérence des artefacts entraînés."""
import os
import sys
import unittest

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "model"))

import sources  # noqa: E402

ARTIFACTS_DIR = os.path.join(BASE_DIR, "model", "artifacts")


class TestFeaturesCard(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([{
            "Time": 3600 * 13 + 30,
            "Amount": 149.62,
            **{f"V{i}": float(i) for i in range(1, 29)},
        }])

    def test_colonnes_et_montant(self):
        X, _ = sources._features_card(self.df)
        self.assertEqual(len(X), 1)
        self.assertIn("log_montant", X.columns)
        self.assertIn("heure", X.columns)
        self.assertAlmostEqual(float(X["log_montant"].iloc[0]), float(np.log1p(149.62)), places=5)
        self.assertEqual(X["heure"].iloc[0], 13)
        self.assertEqual(X["jour"].iloc[0], 0)

    def test_pas_de_colonne_cible(self):
        X, _ = sources._features_card(self.df)
        self.assertNotIn("Class", X.columns)


class TestFeaturesEcommerce(unittest.TestCase):
    def setUp(self):
        self.etat = {"categories": ["grocery_pos", "shopping_net"], "marchands": ["m1", "m2"]}
        self.df = pd.DataFrame([
            {
                "trans_date_trans_time": "2020-06-22 23:30:00", "cc_num": "C1",
                "merchant": "m1", "category": "grocery_pos", "amt": 50.0,
                "dob": "1980-01-01", "city_pop": 50000,
                "lat": 0.0, "long": 0.0, "merch_lat": 0.0, "merch_long": 1.0,
                "unix_time": 1371816865,
            },
            {
                "trans_date_trans_time": "2020-06-22 23:45:00", "cc_num": "C1",
                "merchant": "inconnu", "category": "shopping_net", "amt": 20.0,
                "dob": "1980-01-01", "city_pop": 50000,
                "lat": 0.0, "long": 0.0, "merch_lat": 0.0, "merch_long": 1.0,
                "unix_time": 1371817765,
            },
        ])

    def test_features_temporelles_et_distance(self):
        X, _ = sources._features_ecommerce(self.df, self.etat)
        self.assertEqual(X["est_nuit"].iloc[0], 1)
        self.assertAlmostEqual(float(X["distance_km"].iloc[0]), 111.19, places=1)
        self.assertIn("categorie_grocery_pos", X.columns)
        self.assertIn("marchand_autre", X.columns)

    def test_historique_client_causal(self):
        """La première transaction ne voit pas la seconde (compteur passé uniquement)."""
        X, _ = sources._features_ecommerce(self.df, self.etat, historique={})
        self.assertEqual(X["nb_trans_avant"].tolist(), [0.0, 1.0])
        self.assertEqual(X["log_seconds_depuis"].iloc[0], 0.0)
        self.assertGreater(X["log_seconds_depuis"].iloc[1], 0.0)


class TestFeaturesPaysim(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([
            {"step": 25, "type": "TRANSFER", "amount": 1000.0},
            {"step": 25, "type": "PAYMENT", "amount": 10.0},
        ])

    def test_pas_de_soldes_ni_de_fuite(self):
        X, _ = sources._features_paysim(self.df)
        for interdit in ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
                         "newbalanceDest", "isFlaggedFraud", "isFraud"]:
            self.assertNotIn(interdit, X.columns)

    def test_type_et_calendrier(self):
        X, _ = sources._features_paysim(self.df)
        self.assertEqual(X["heure"].iloc[0], 1)
        self.assertEqual(X["jour"].iloc[0], 1)
        self.assertEqual(X["type_TRANSFER"].iloc[0], 1)
        self.assertEqual(X["type_PAYMENT"].iloc[1], 1)


class TestFeaturesBank(unittest.TestCase):
    def setUp(self):
        self.etat = {
            "types": ["ATM", "Paiement électronique"],
            "statuts": ["Validé", "Echoué"],
            "localisations": ["Dakar", "Thiès"],
        }
        self.df = pd.DataFrame([
            {
                "ID Clients": "C1", "Type de transaction": "ATM",
                "Status operation": "Validé", "Localisation": "Dakar",
                "Date": "2024-01-01 10:00:00", "Montant": 100.0,
            },
            {
                "ID Clients": "C1", "Type de transaction": "Paiement électronique",
                "Status operation": "Validé", "Localisation": "Thiès",
                "Date": "2024-01-03 23:00:00", "Montant": 250.0,
            },
        ])

    def test_historique_strictement_anterieur(self):
        X, _ = sources._features_bank(self.df, self.etat, historique={})
        self.assertEqual(X["nb_trans_passees"].tolist(), [0.0, 1.0])
        self.assertEqual(X["nb_trans_7j"].tolist(), [0.0, 1.0])
        self.assertEqual(X["log_seconds_depuis"].iloc[0], 0.0)
        self.assertGreater(X["log_seconds_depuis"].iloc[1], 0.0)

    def test_nouveau_client_valeurs_neutres(self):
        X, _ = sources._features_bank(self.df, self.etat, historique=None)
        self.assertEqual(X["nb_trans_passees"].tolist(), [0.0, 0.0])
        self.assertEqual(X["nb_trans_7j"].tolist(), [0.0, 0.0])
        self.assertEqual(X["ecart_log_montant_7j"].tolist(), [0.0, 0.0])

    def test_pas_de_fuite_ni_identifiant(self):
        X, _ = sources._features_bank(self.df, self.etat, historique={})
        for interdit in ["Target", "ID Clients", "Numero de compte", "Identifiant operation"]:
            self.assertNotIn(interdit, X.columns)
        self.assertIn("type_paiement_electronique", X.columns)




    def test_artefacts_presents_et_coherents(self):
        for source in sources.CHEMINS:
            chemin = os.path.join(ARTIFACTS_DIR, f"{source}.pkl")
            if not os.path.exists(chemin):
                self.skipTest(f"Artefact absent : {chemin} (lancer model/train_sources.py)")
            artefact = joblib.load(chemin)
            self.assertEqual(artefact["source"], source)
            self.assertIn("model", artefact)
            self.assertIn("echantillon_brut", artefact)
            y = np.asarray(artefact["eval_y"]).astype(int)
            proba = np.asarray(artefact["eval_proba"]).astype(float)
            self.assertEqual(len(y), len(proba))
            self.assertTrue(set(np.unique(y)).issubset({0, 1}))
            self.assertTrue(((proba >= 0) & (proba <= 1)).all())

            # Les features produites pour l'échantillon brut doivent correspondre au modèle.
            X = sources.preparer_lignes(source, artefact["echantillon_brut"], artefact.get("etat"))
            X = X.reindex(columns=artefact["feature_columns"], fill_value=0)
            model = artefact["model"]
            names = getattr(model, "feature_names_in_", None)
            payload = X.to_numpy(np.float32)
            if names is not None:
                payload = pd.DataFrame(payload, columns=list(names))
            p = model.predict_proba(payload)
            self.assertEqual(p.shape[0], len(artefact["echantillon_brut"]))

    def test_echantillons_sans_donnees_personnelles(self):
        """Les artefacts versionnés ne doivent contenir aucune colonne identifiante."""
        interdits = {
            "cc_num", "first", "last", "street", "city", "state", "zip", "job",
            "gender", "dob", "trans_num", "nameorig", "namedest",
            "oldbalanceorg", "newbalanceorig", "oldbalancedest", "newbalancedest",
            "id clients", "numero de compte", "identifiant operation",
        }
        for source in sources.CHEMINS:
            chemin = os.path.join(ARTIFACTS_DIR, f"{source}.pkl")
            if not os.path.exists(chemin):
                self.skipTest(f"Artefact absent : {chemin}")
            artefact = joblib.load(chemin)
            colonnes = {str(c).lower() for c in artefact["echantillon_brut"].columns}
            presentes = colonnes & interdits
            self.assertFalse(presentes, f"{source} expose des colonnes sensibles : {presentes}")


if __name__ == "__main__":
    unittest.main()
