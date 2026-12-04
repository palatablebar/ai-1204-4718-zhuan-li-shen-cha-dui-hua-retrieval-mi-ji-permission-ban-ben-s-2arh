"""Unit tests for M3 acl_pre_filter: row-level clearance pruning and optimistic locks (TRAP-26, TRAP-43, TRAP-54)."""

from __future__ import annotations

import unittest
from pathlib import Path

from patent_rag_vault.acl_pre_filter import (
    AclOptimisticLockError,
    AclPreFilterService,
)
from patent_rag_vault.core.vault_db import VaultDB

BASELINE_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "patent_corpus_baseline.json"


class TestAclPreFilter(unittest.TestCase):
    """Dedicated unit tests for pre-retrieval security clearance & department isolation."""

    def setUp(self) -> None:
        self.db = VaultDB(":memory:")
        self.db.seed_from_baseline_file(BASELINE_PATH)
        self.acl = AclPreFilterService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_clearance_and_department_pruning_blocks_higher_security_docs(self) -> None:
        """Public-level chemical examiner only accesses level-0 H01M patent, pruning secret/other depts."""
        decision = self.acl.pre_filter_documents("EXM-PUB-03")
        self.assertEqual(decision.status_code, "PERMITTED")
        self.assertEqual(decision.permitted_doc_ids, ("PAT-CN2024100881",))
        denied_reasons = {rec.doc_id: rec.reason_code for rec in decision.denied_records}
        self.assertEqual(denied_reasons["PAT-CN2024101542"], "CLEARANCE_INSUFFICIENT")
        self.assertEqual(denied_reasons["PAT-CN2024102209"], "CLEARANCE_INSUFFICIENT")
        self.assertEqual(denied_reasons["PAT-CN2024103977"], "CLEARANCE_INSUFFICIENT")

    def test_department_and_ipc_isolation_between_groups(self) -> None:
        """Chemical examiner with level-2 clearance cannot view semiconductor department patents."""
        decision = self.acl.pre_filter_documents("EXM-CHEM-01")
        self.assertEqual(
            decision.permitted_doc_ids,
            ("PAT-CN2024100881", "PAT-CN2024101542"),
        )
        denied_reasons = {rec.doc_id: rec.reason_code for rec in decision.denied_records}
        self.assertEqual(denied_reasons["PAT-CN2024102209"], "DEPARTMENT_MISMATCH")
        self.assertEqual(denied_reasons["PAT-CN2024103977"], "CLEARANCE_INSUFFICIENT")

    def test_empty_after_acl_filter_and_revoked_examiner_safe_status(self) -> None:
        """TRAP-43: zero permitted documents returns explicit status and 0.0 ratio without 0/0 error."""
        revoked_decision = self.acl.pre_filter_documents("EXM-REVOKED-04")
        self.assertEqual(revoked_decision.status_code, "EXAMINER_REVOKED")
        self.assertEqual(revoked_decision.permitted_doc_ids, ())
        self.assertEqual(revoked_decision.access_ratio, 0.0)

        # Active examiner whose candidate doc subset has zero permitted items
        empty_subset = self.acl.pre_filter_documents("EXM-PUB-03", candidate_doc_ids=["PAT-CN2024103977"])
        self.assertEqual(empty_subset.status_code, "EMPTY_AFTER_ACL_FILTER")
        self.assertEqual(empty_subset.permitted_doc_ids, ())
        self.assertEqual(empty_subset.access_ratio, 0.0)

        # Empty document list edge case
        empty_all = self.acl.pre_filter_documents("EXM-CHEM-01", candidate_doc_ids=[])
        self.assertEqual(empty_all.status_code, "EMPTY_AFTER_ACL_FILTER")
        self.assertEqual(empty_all.access_ratio, 0.0)

    def test_unknown_examiner_denied_explicitly(self) -> None:
        """Unregistered examiner receives EXAMINER_NOT_FOUND and zero permitted docs."""
        decision = self.acl.pre_filter_documents("EXM-UNKNOWN-999")
        self.assertEqual(decision.status_code, "EXAMINER_NOT_FOUND")
        self.assertEqual(decision.permitted_doc_ids, ())

    def test_optimistic_lock_rejects_stale_acl_update(self) -> None:
        """TRAP-26: stale lock_version cannot overwrite newer ACL revocation or clearance change."""
        grant = self.acl.get_examiner_clearance("EXM-CHEM-01")
        assert grant is not None
        self.assertEqual(grant.lock_version, 1)

        res = self.acl.update_clearance(
            examiner_id="EXM-CHEM-01",
            expected_lock_version=1,
            max_security_level=1,
            reason="downgrade_to_internal",
        )
        self.assertEqual(res.new_lock_version, 2)

        with self.assertRaises(AclOptimisticLockError) as ctx:
            self.acl.update_clearance(
                examiner_id="EXM-CHEM-01",
                expected_lock_version=1,
                max_security_level=3,
                reason="stale_escalation_attempt",
            )
        self.assertEqual(ctx.exception.actual_version, 2)
        latest = self.acl.get_examiner_clearance("EXM-CHEM-01")
        assert latest is not None
        self.assertEqual(latest.max_security_level, 1)

    def test_acl_revocation_bumps_epoch_records_tombstone_and_purges_cache(self) -> None:
        """TRAP-54: revoking an examiner's ACL increments acl_epoch and purges stale cache rows."""
        acl_epoch_before, ver_epoch_before = self.db.get_epochs()
        self.db.put_cache_entry(
            cache_key="CACHE-EXM-SEMI-02-OLD",
            examiner_id="EXM-SEMI-02",
            query_hash="QHASH-1",
            acl_epoch=acl_epoch_before,
            version_epoch=ver_epoch_before,
            config_digest="CFG-1",
            payload={"status_code": "OK", "hits": []},
        )
        mutation = self.acl.revoke_clearance(
            examiner_id="EXM-SEMI-02",
            expected_lock_version=1,
            reason="role_transfer",
        )
        self.assertEqual(mutation.new_acl_epoch, acl_epoch_before + 1)
        self.assertEqual(mutation.purged_cache_entries, 1)
        self.assertFalse(mutation.active)
        tombstones = self.db.list_tombstones(target_type="ACL_GRANT")
        self.assertEqual(len(tombstones), 1)
        self.assertEqual(tombstones[0]["target_id"], "EXM-SEMI-02")


if __name__ == "__main__":
    unittest.main()
