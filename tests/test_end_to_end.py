"""End-to-end integration tests covering CLI, HTTP dispatch, SQLite WAL propagation, and dirty inputs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from patent_rag_vault.cli import run_degraded_scenario, run_demo_scenario
from patent_rag_vault.core.vault_db import VaultDB
from patent_rag_vault.rag_tribunal import RagTribunalService
from patent_rag_vault.server import dispatch_request

BASELINE_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "patent_corpus_baseline.json"
POLICY_PATH = Path(__file__).resolve().parents[1] / "configs" / "vault_policy.json"


class TestEndToEndWorkflow(unittest.TestCase):
    """Integration tests across CLI commands, HTTP dispatcher, SQLite WAL, and TRAP invariants."""

    def test_cli_demo_scenario_full_pipeline_and_wal_mode(self) -> None:
        """Demo scenario executes calibration, batch invariance, cache hit, invalidation, and ACL revocation."""
        report = run_demo_scenario()
        self.assertEqual(report["mode"], "demo")
        self.assertEqual(report["journal_mode"], "wal")
        self.assertTrue(report["batch_invariance_verified"])
        self.assertLess(
            report["calibration"]["calibrated_ece"],
            report["calibration"]["raw_ece"],
        )
        self.assertEqual(report["cached_repeat_status"], "HIT")
        for turn in report["initial_turn_statuses"]:
            self.assertEqual(turn["answer_status"], "GROUNDED_ANSWER")
            self.assertTrue(turn["all_offsets_verified"])
        self.assertEqual(report["post_revocation_answer_status"], "REFUSED_NO_ACCESSIBLE_EVIDENCE")
        self.assertGreaterEqual(report["audit_summary"]["total_tombstones"], 2)

    def test_cli_degraded_scenario_handles_dirty_acl_ood_overlap_and_stale_lock(self) -> None:
        """Degraded scenario validates TRAP-25, TRAP-26, TRAP-43, TRAP-44 graceful failures."""
        report = run_degraded_scenario()
        self.assertEqual(report["mode"], "degraded")
        self.assertTrue(report["window_overlap_blocked"])
        self.assertTrue(report["stale_lock_blocked"])

        by_case = {item["case_id"]: item for item in report["degraded_cases"]}
        self.assertEqual(by_case["DEG-ACL-DENIED"]["answer_status"], "REFUSED_NO_ACCESSIBLE_EVIDENCE")
        self.assertEqual(by_case["DEG-REVOKED-EXAMINER"]["acl_status"], "EXAMINER_REVOKED")
        self.assertEqual(by_case["DEG-OOD-UNGROUNDED"]["answer_status"], "REFUSED_NO_ACCESSIBLE_EVIDENCE")
        self.assertEqual(by_case["DEG-EXPIRED-WINDOW"]["retrieval_status"], "NO_ACTIVE_EDITIONS")

    def test_http_dispatch_routes_and_cross_module_propagation(self) -> None:
        """HTTP dispatcher enforces healthz, ask, batch ask, edition overlap 409, and ACL revocation 200/409."""
        with tempfile.TemporaryDirectory(prefix="patent_http_e2e_") as tmp_dir:
            db_path = Path(tmp_dir) / "http_vault.sqlite3"
            db = VaultDB(db_path)
            try:
                db.seed_from_baseline_file(BASELINE_PATH)
                tribunal = RagTribunalService.from_vault_and_policy(db, POLICY_PATH)

                code, health = dispatch_request(tribunal, "GET", "/healthz")
                self.assertEqual(code, 200)
                self.assertEqual(health["journal_mode"], "wal")

                code, routes = dispatch_request(tribunal, "GET", "/routes")
                self.assertEqual(code, 200)
                self.assertGreaterEqual(len(routes["routes"]), 8)

                # Ask as semiconductor examiner before ACL revocation
                ask_body = {
                    "session_id": "HTTP-S1",
                    "examiner_id": "EXM-SEMI-02",
                    "as_of": "2025-08-15T12:00:00Z",
                    "history": [
                        {"role": "examiner", "text": "查阅硅光FMCW激光雷达相干接收芯片方案。"}
                    ],
                    "current_query": "该激光雷达芯片的MZI延时臂光程差和250m测距精度是多少？",
                }
                code, ans1 = dispatch_request(tribunal, "POST", "/api/ask", ask_body)
                self.assertEqual(code, 200)
                self.assertEqual(ans1["answer_status"], "GROUNDED_ANSWER")
                self.assertTrue(ans1["all_offsets_verified"])

                # Attempt overlapping edition registration -> 409 Conflict (TRAP-25)
                code, conflict = dispatch_request(
                    tribunal,
                    "POST",
                    "/api/editions/register",
                    {
                        "doc_id": "PAT-CN2024102209",
                        "edition_id": "PAT-CN2024102209-CONFLICT",
                        "edition_label": "CONFLICT_EDITION",
                        "effective_from": "2025-05-01T00:00:00Z",
                        "effective_until": "2026-01-01T00:00:00Z",
                        "body_text": "【权利要求1】重叠时间窗冲突测试。",
                    },
                )
                self.assertEqual(code, 409)
                self.assertEqual(conflict["error"], "WINDOW_OVERLAP_CONFLICT")

                # Revoke EXM-SEMI-02 clearance -> 200, then stale lock retry -> 409 (TRAP-26, TRAP-54)
                code, rev_res = dispatch_request(
                    tribunal,
                    "POST",
                    "/api/acl/revoke",
                    {
                        "examiner_id": "EXM-SEMI-02",
                        "expected_lock_version": 1,
                        "reason": "department_reassignment",
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(rev_res["acl_epoch"], 2)

                code, stale_res = dispatch_request(
                    tribunal,
                    "POST",
                    "/api/acl/revoke",
                    {
                        "examiner_id": "EXM-SEMI-02",
                        "expected_lock_version": 1,
                        "reason": "stale_duplicate_revoke",
                    },
                )
                self.assertEqual(code, 409)
                self.assertEqual(stale_res["error"], "OPTIMISTIC_LOCK_CONFLICT")

                # Same query after ACL revocation must immediately be blocked and refused
                code, ans2 = dispatch_request(tribunal, "POST", "/api/ask", ask_body)
                self.assertEqual(code, 200)
                self.assertEqual(ans2["acl_status"], "EXAMINER_REVOKED")
                self.assertEqual(ans2["answer_status"], "REFUSED_NO_ACCESSIBLE_EVIDENCE")
                self.assertEqual(ans2["citations"], [])

                code, audit = dispatch_request(tribunal, "GET", "/api/audit")
                self.assertEqual(code, 200)
                self.assertEqual(audit["total_receipts"], 2)
                self.assertEqual(audit["total_tombstones"], 1)
            finally:
                db.close()

    def test_http_batch_endpoint_preserves_batch_invariance(self) -> None:
        """POST /api/ask/batch returns identical rankings and confidence as individual /api/ask calls."""
        db = VaultDB(":memory:")
        try:
            db.seed_from_baseline_file(BASELINE_PATH)
            tribunal = RagTribunalService.from_vault_and_policy(db, POLICY_PATH)
            req_items = [
                {
                    "session_id": "HB-1",
                    "examiner_id": "EXM-CHEM-01",
                    "as_of": "2025-08-15T12:00:00Z",
                    "current_query": "高镍正极材料LiNi₀.₈Co₀.₁Mn₀.₁O₂双层包覆与残余Li₂CO₃",
                    "use_cache": False,
                },
                {
                    "session_id": "HB-2",
                    "examiner_id": "EXM-SEMI-02",
                    "as_of": "2025-08-15T12:00:00Z",
                    "current_query": "低温Cu-Cu/SiO₂混合键合铜焊盘凹陷深度",
                    "use_cache": False,
                },
            ]
            single_responses = [
                dispatch_request(tribunal, "POST", "/api/ask", item)[1]
                for item in req_items
            ]
            code, batch_resp = dispatch_request(
                tribunal,
                "POST",
                "/api/ask/batch",
                {"requests": req_items},
            )
            self.assertEqual(code, 200)
            self.assertEqual(batch_resp["count"], 2)
            for s_item, b_item in zip(single_responses, batch_resp["receipts"]):
                self.assertEqual(s_item["hits"], b_item["hits"])
                self.assertEqual(s_item["citations"], b_item["citations"])
                self.assertEqual(s_item["calibrated_confidence"], b_item["calibrated_confidence"])
        finally:
            db.close()

    def test_sqlite_wal_persists_state_across_fresh_connections(self) -> None:
        """State written by one VaultDB connection is immediately visible to a reopened instance."""
        with tempfile.TemporaryDirectory(prefix="patent_wal_reopen_") as tmp_dir:
            db_path = Path(tmp_dir) / "reopen.sqlite3"
            db1 = VaultDB(db_path)
            db1.seed_from_baseline_file(BASELINE_PATH)
            t1 = RagTribunalService.from_vault_and_policy(db1, POLICY_PATH)
            t1.invalidate_edition_and_propagate(
                edition_id="PAT-CN2024101542-REV1",
                expected_lock_version=1,
                reason="persisted_withdrawal",
            )
            db1.close()

            db2 = VaultDB(db_path)
            try:
                t2 = RagTribunalService.from_vault_and_policy(db2, POLICY_PATH)
                ed = t2.version_invalidator.get_edition("PAT-CN2024101542-REV1")
                assert ed is not None
                self.assertEqual(ed.status, "INVALIDATED")
                self.assertEqual(ed.lock_version, 2)
                _, ver_epoch = db2.get_epochs()
                self.assertEqual(ver_epoch, 2)
            finally:
                db2.close()


if __name__ == "__main__":
    unittest.main()
