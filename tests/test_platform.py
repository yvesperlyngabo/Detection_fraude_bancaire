"""Tests de la plateforme FraudGuard AI (persistance, RBAC, scoring, pages)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

TEST_DB = Path(tempfile.gettempdir()) / "fraudguard_pytest.db"
os.environ["FRAUDGUARD_DB"] = str(TEST_DB)
for suffix in ("", "-wal", "-shm"):
    try:
        Path(str(TEST_DB) + suffix).unlink()
    except FileNotFoundError:
        pass

from core import auth, db, ml, seed, services  # noqa: E402


class TestPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed.ensure_seeded()

    def test_seed_volumes_and_audit(self):
        self.assertGreaterEqual(db.scalar("SELECT COUNT(*) FROM users"), 5)
        self.assertEqual(db.scalar("SELECT COUNT(*) FROM models"), 3)
        self.assertGreater(db.scalar("SELECT COUNT(*) FROM transactions"), 300)
        self.assertGreater(db.scalar("SELECT COUNT(*) FROM alerts"), 20)
        self.assertGreaterEqual(db.scalar("SELECT COUNT(*) FROM investigations"), 8)
        ok, count, anomaly = db.verify_audit_chain()
        self.assertTrue(ok, anomaly)
        self.assertGreater(count, 0)

    def test_model_integrity_and_metrics(self):
        for _, model in services.list_models().iterrows():
            ok, message = services.verify_model_integrity(model.to_dict())
            self.assertTrue(ok, message)
            self.assertEqual(model["status"], "VALIDATED")
            self.assertTrue(0.0 <= model["auc_pr"] <= 1.0)
            self.assertTrue(0.0 <= model["roc_auc"] <= 1.0)

    def test_score_decision_coherence(self):
        for channel in ml.CHANNELS:
            proba = ml.load_artifact(channel)["eval_proba"]
            scores = ml.score_from_probability(channel, proba)
            self.assertTrue(((scores >= 0) & (scores <= 100)).all())
            for p, s in zip(proba[:2000], scores[:2000]):
                level = ml.risk_level(channel, s)
                decision = ml.decision_for(channel, p)
                if decision == "ACCEPT":
                    self.assertEqual(level, "LOW")
                elif decision == "REVIEW":
                    self.assertIn(level, {"MEDIUM", "HIGH"})
                else:
                    self.assertEqual(level, "CRITICAL")

    def test_no_personal_data_persisted(self):
        forbidden = ["cc_num", "trans_num", "nameorig", "namedest", "street", "zip", "dob"]
        rows = db.query_df("SELECT features_json, preview_json FROM transactions LIMIT 200")
        for _, row in rows.iterrows():
            blob = (row["features_json"] + row["preview_json"]).lower()
            for token in forbidden:
                self.assertNotIn(token, blob)
            json.loads(row["features_json"])
            json.loads(row["preview_json"])

    def test_roles_permissions(self):
        admin = auth.get_user_by_email("admin@fraudguard.ai")
        analyst = auth.get_user_by_email("analyst@fraudguard.ai")
        auditor = auth.get_user_by_email("auditor@fraudguard.ai")
        viewer = auth.get_user_by_email("viewer@fraudguard.ai")
        self.assertTrue(auth.can(admin, "users"))
        self.assertTrue(auth.can(admin, "audit"))
        self.assertFalse(auth.can(analyst, "users"))
        self.assertFalse(auth.can(analyst, "audit"))
        self.assertTrue(auth.can(auditor, "audit"))
        self.assertFalse(auth.can(auditor, "alerts"))
        self.assertFalse(auth.can(viewer, "investigations"))

    def test_alert_and_investigation_workflow(self):
        alert = db.query_one(
            "SELECT * FROM alerts WHERE id NOT IN "
            "(SELECT COALESCE(alert_id, '') FROM investigations) LIMIT 1"
        )
        self.assertIsNotNone(alert)
        services.update_alert(
            alert["id"], "analyst@fraudguard.ai", "analyst",
            status="ACKNOWLEDGED", note="Prise en charge de test.",
        )
        self.assertEqual(services.get_alert(alert["id"])["status"], "ACKNOWLEDGED")
        inv_id = services.create_investigation(alert["id"], "investigator@fraudguard.ai", "investigator")
        services.add_investigation_note(inv_id, "investigator@fraudguard.ai", "Note de test.")
        services.update_investigation(
            inv_id, "investigator@fraudguard.ai", "investigator",
            status="CLOSED", classification="FALSE_POSITIVE",
            conclusion="Vérification de test : aucun élément frauduleux.",
        )
        inv = services.get_investigation(inv_id)
        self.assertEqual(inv["classification"], "FALSE_POSITIVE")
        self.assertEqual(inv["status"], "CLOSED")
        self.assertFalse(services.investigation_notes(inv_id).empty)

    def test_streamlit_pages_smoke(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=180).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(len(at.sidebar.radio[0].options), 11)
        for label in list(at.sidebar.radio[0].options):
            at.sidebar.radio[0].set_value(label).run()
            self.assertEqual(len(at.exception), 0, f"{label}: {[e.value for e in at.exception]}")


if __name__ == "__main__":
    unittest.main()
