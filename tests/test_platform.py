"""Tests de la plateforme FraudGuard AI (persistance, RBAC, MFA, scoring, pages)."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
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

from core import auth, db, export, imports, ml, search, security, seed, services  # noqa: E402

ANALYST_EMAIL = "analyst.test@fraudguard.local"
ANALYST_PASSWORD = "Analyste#2026x"
VIEWER_EMAIL = "viewer.test@fraudguard.local"
VIEWER_PASSWORD = "Viewer#2026xy"


class TestPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed.ensure_seeded()
        cls.admin = auth.get_user_by_email(auth.ADMIN_EMAIL)
        cls.analyst = auth.create_member(
            ANALYST_EMAIL, "Analyste Test", "analyst", ANALYST_PASSWORD,
            auth.ADMIN_EMAIL, "admin",
        )
        cls.viewer = auth.create_member(
            VIEWER_EMAIL, "Observateur Test", "viewer", VIEWER_PASSWORD,
            auth.ADMIN_EMAIL, "admin",
        )

    # ------------------------------------------------------------------
    # Données et modèles
    # ------------------------------------------------------------------
    def test_seed_volumes_and_audit(self):
        self.assertGreaterEqual(db.scalar("SELECT COUNT(*) FROM users"), 3)
        self.assertEqual(db.scalar("SELECT COUNT(*) FROM models"), len(ml.CHANNELS))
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

    # ------------------------------------------------------------------
    # Authentification, MFA et RBAC
    # ------------------------------------------------------------------
    def test_authentication_and_mfa(self):
        result = auth.authenticate(ANALYST_EMAIL, ANALYST_PASSWORD)
        self.assertTrue(result["ok"])
        self.assertFalse(auth.authenticate(ANALYST_EMAIL, "Mauvais#2026x")["ok"])
        self.assertFalse(auth.authenticate("inconnu@fraudguard.local", "x")["ok"])

        user = auth.get_user_by_email(ANALYST_EMAIL)
        secret = auth.begin_mfa_enrollment(user)
        code = security.totp_code(secret)
        self.assertTrue(auth.confirm_mfa_enrollment(user, secret, code))
        user = auth.get_user(user["id"])
        self.assertTrue(user["mfa_enrolled"])
        # Le même pas TOTP ne doit pas pouvoir être rejoué.
        self.assertFalse(auth.verify_mfa(user, code))
        next_code = security.totp_code(secret, for_time=time.time() + security.TOTP_STEP)
        self.assertTrue(auth.verify_mfa(user, next_code))

    def test_lockout_after_failed_attempts(self):
        for _ in range(security.MAX_FAILED_ATTEMPTS):
            self.assertFalse(auth.authenticate(VIEWER_EMAIL, "Erreur#2026x")["ok"])
        locked = auth.authenticate(VIEWER_EMAIL, VIEWER_PASSWORD)
        self.assertFalse(locked["ok"])
        self.assertEqual(locked["reason"], "locked")

    def test_roles_permissions(self):
        self.assertTrue(auth.can(self.admin, "users"))
        self.assertTrue(auth.can(self.admin, "audit"))
        self.assertTrue(auth.has_perm(self.admin, "users.manage"))
        self.assertFalse(auth.can(self.analyst, "users"))
        self.assertFalse(auth.can(self.analyst, "audit"))
        self.assertTrue(auth.can(self.analyst, "alerts"))
        self.assertTrue(auth.has_perm(self.analyst, "alerts.manage"))
        self.assertFalse(auth.has_perm(self.analyst, "users.manage"))
        self.assertTrue(auth.can(self.viewer, "monitoring"))
        self.assertFalse(auth.can(self.viewer, "transactions"))
        self.assertFalse(auth.has_perm(self.viewer, "transactions.read"))

    def test_navigation_filtered_by_role(self):
        self.assertEqual(len(auth.nav_items(self.admin)), 11)
        self.assertEqual(len(auth.nav_items(self.analyst)), 9)
        self.assertEqual([key for _, _, key in auth.nav_items(self.viewer)],
                         ["dashboard", "monitoring", "settings"])

    def test_legacy_demo_accounts_disabled(self):
        for email in auth.LEGACY_EMAILS:
            user = auth.get_user_by_email(email)
            if user:
                self.assertFalse(user["active"])
        self.assertFalse(auth.authenticate("admin@fraudguard.ai", "admin")["ok"])

    # ------------------------------------------------------------------
    # Pagination, exports et vues sauvegardées
    # ------------------------------------------------------------------
    def test_server_side_pagination_and_exports(self):
        total = services.transactions_count(period_days=365)
        self.assertGreater(total, 10)
        page1, total1 = services.transactions_page(period_days=365, page=1, page_size=10)
        page2, total2 = services.transactions_page(period_days=365, page=2, page_size=10)
        self.assertEqual(total1, total)
        self.assertEqual(total2, total)
        self.assertEqual(len(page1), 10)
        self.assertEqual(len(page2), 10)
        self.assertFalse(set(page1["id"]) & set(page2["id"]))
        exported = services.transactions_export_df(period_days=365)
        self.assertEqual(len(exported), total)
        self.assertGreater(len(exported), len(page1))

        alerts_total = services.alerts_count(period_days=365)
        alerts_page, got_alerts = services.alerts_page(period_days=365, page=1, page_size=5)
        self.assertEqual(got_alerts, alerts_total)
        self.assertEqual(len(alerts_page), min(5, alerts_total))
        self.assertEqual(len(services.alerts_export_df(period_days=365)), alerts_total)

        inv_total = services.investigations_count()
        inv_page, got_inv = services.investigations_page(page=1, page_size=5)
        self.assertEqual(got_inv, inv_total)
        self.assertEqual(len(inv_page), min(5, inv_total))
        self.assertEqual(len(services.investigations_export_df()), inv_total)

    def test_csv_and_pdf_exports(self):
        frame = services.transactions_export_df(period_days=365).head(15)
        csv_bytes, csv_name = export.dataframe_to_csv(frame, "test.csv")
        self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b";", csv_bytes)
        self.assertEqual(csv_name, "test.csv")
        pdf_bytes, _ = export.dataframe_to_pdf(frame, "Export de test", "Sous-titre")
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 1000)

    def test_saved_views_personal_and_shared(self):
        personal = services.save_view(
            self.admin["email"], "Cartes à risque", "transactions",
            {"tx_channel": "card_banking"}, False, self.admin["email"], "admin",
        )
        admin_views = services.list_saved_views(self.admin["email"], "transactions", "admin")
        self.assertTrue(any(view["id"] == personal for view in admin_views))
        analyst_views = services.list_saved_views(
            self.analyst["email"], "transactions", "analyst")
        self.assertFalse(any(view["id"] == personal for view in analyst_views))
        with self.assertRaises(ValueError):
            services.delete_saved_view(
                personal, self.analyst["email"], False, self.analyst["email"], "analyst")

        shared = services.save_view(
            self.admin["email"], "Vue partagée", "transactions", {}, True,
            self.admin["email"], "admin",
        )
        analyst_views = services.list_saved_views(
            self.analyst["email"], "transactions", "analyst")
        self.assertTrue(any(view["id"] == shared for view in analyst_views))
        services.delete_saved_view(
            personal, self.admin["email"], True, self.admin["email"], "admin")
        self.assertFalse(any(
            view["id"] == personal for view in
            services.list_saved_views(self.admin["email"], "transactions", "admin")))

    def test_global_search_respects_permissions(self):
        tx = db.query_one("SELECT external_id FROM transactions LIMIT 1")
        query = tx["external_id"][:10]
        admin_results = search.search_all(query, self.admin, limit=3)
        self.assertIn("transactions", admin_results)
        self.assertTrue(all(len(rows) <= 3 for rows in admin_results.values()))
        viewer_results = search.search_all(query, self.viewer, limit=3)
        self.assertNotIn("transactions", viewer_results)
        self.assertNotIn("users", viewer_results)
        self.assertNotIn("audit", viewer_results)
        self.assertEqual(search.search_all("x", self.admin), {})

    # ------------------------------------------------------------------
    # Import CSV robuste
    # ------------------------------------------------------------------
    def test_import_is_idempotent_and_rejects_invalid_rows(self):
        payload = "step,type,amount\n1,TRANSFER,1200\n2,CASH_OUT,2500\n3,PAYMENT,75\n"
        report = imports.run_import(
            io.StringIO(payload), "mobile_money", auth.ADMIN_EMAIL, "admin", "lot_test.csv")
        self.assertEqual(report.status, "COMPLETED")
        self.assertEqual(report.total, 3)
        self.assertEqual(report.inserted, 3)
        self.assertEqual(report.rejected, 0)

        repeated = imports.run_import(
            io.StringIO(payload), "mobile_money", auth.ADMIN_EMAIL, "admin", "lot_test.csv")
        self.assertEqual(repeated.inserted, 0)
        self.assertEqual(repeated.duplicates, 3)

        mixed = "step,type,amount\n4,TRANSFER,not-a-number\n5,CASH_OUT,100\n"
        partial = imports.run_import(
            io.StringIO(mixed), "mobile_money", auth.ADMIN_EMAIL, "admin", "lot_mixed.csv")
        self.assertEqual(partial.inserted, 1)
        self.assertEqual(partial.rejected, 1)
        self.assertTrue(partial.errors)

        missing = imports.run_import(
            io.StringIO("step,type\n6,TRANSFER\n"), "mobile_money",
            auth.ADMIN_EMAIL, "admin", "lot_missing.csv",
        )
        self.assertEqual(missing.status, "FAILED")
        self.assertIn("amount", missing.missing)
        self.assertFalse(imports.import_batches().empty)

    # ------------------------------------------------------------------
    # Parcours métier
    # ------------------------------------------------------------------
    def test_alert_and_investigation_workflow(self):
        alert = db.query_one(
            "SELECT * FROM alerts WHERE id NOT IN "
            "(SELECT COALESCE(alert_id, '') FROM investigations) LIMIT 1"
        )
        self.assertIsNotNone(alert)
        services.update_alert(
            alert["id"], ANALYST_EMAIL, "analyst",
            status="ACKNOWLEDGED", note="Prise en charge de test.",
        )
        self.assertEqual(services.get_alert(alert["id"])["status"], "ACKNOWLEDGED")
        inv_id = services.create_investigation(alert["id"], ANALYST_EMAIL, "analyst")
        services.add_investigation_note(inv_id, ANALYST_EMAIL, "Note de test.")
        services.update_investigation(
            inv_id, ANALYST_EMAIL, "analyst",
            status="CLOSED", classification="FALSE_POSITIVE",
            conclusion="Vérification de test : aucun élément frauduleux.",
        )
        inv = services.get_investigation(inv_id)
        self.assertEqual(inv["classification"], "FALSE_POSITIVE")
        self.assertEqual(inv["status"], "CLOSED")
        self.assertFalse(services.investigation_notes(inv_id).empty)

    # ------------------------------------------------------------------
    # Interface Streamlit
    # ------------------------------------------------------------------
    def test_streamlit_pages_smoke(self):
        from streamlit.testing.v1 import AppTest

        token = auth.create_session(auth.get_user_by_email(auth.ADMIN_EMAIL))
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=180)
        at.session_state[auth.SESSION_KEY] = token
        at.session_state["fg_seeded"] = True
        at.run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        options = list(at.sidebar.radio[0].options)
        self.assertEqual(len(options), 11)
        for label in options:
            at.sidebar.radio[0].set_value(label).run()
            self.assertEqual(len(at.exception), 0, f"{label}: {[e.value for e in at.exception]}")


if __name__ == "__main__":
    unittest.main()
