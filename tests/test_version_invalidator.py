"""Unit tests for M5 version_invalidator: window overlap, optimistic locks, and live invalidation (TRAP-25, TRAP-26, TRAP-54)."""

from __future__ import annotations

import unittest
from pathlib import Path

from patent_rag_vault.core.vault_db import VaultDB
from patent_rag_vault.version_invalidator import (
    EditionOptimisticLockError,
    VersionInvalidatorService,
    WindowOverlapConflict,
)

BASELINE_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "patent_corpus_baseline.json"


class TestVersionInvalidator(unittest.TestCase):
    """Dedicated unit tests for patent edition effective windows and invalidation guards."""

    def setUp(self) -> None:
        self.db = VaultDB(":memory:")
        self.db.seed_from_baseline_file(BASELINE_PATH)
        self.service = VersionInvalidatorService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_overlapping_effective_window_raises_conflict(self) -> None:
        """TRAP-25: registering an edition whose effective window overlaps an active edition fails."""
        with self.assertRaises(WindowOverlapConflict) as ctx:
            self.service.register_edition(
                doc_id="PAT-CN2024100881",
                edition_id="PAT-CN2024100881-OVERLAP",
                edition_label="OVERLAP_DRAFT",
                effective_from="2025-05-01T00:00:00Z",
                effective_until="2026-01-01T00:00:00Z",
                body_text="【权利要求1】重叠生效窗测试稿。",
            )
        self.assertIn("PAT-CN2024100881-REV2", ctx.exception.conflicting_edition_ids)
        self.assertEqual(ctx.exception.overlap_start, "2025-05-01T00:00:00Z")

    def test_adjacent_half_open_windows_and_superseding_transition_succeed(self) -> None:
        """TRAP-25 boundary: closing [t0, t1) and opening [t1, INF) via supersede has zero overlap."""
        res = self.service.register_edition(
            doc_id="PAT-CN2024100881",
            edition_id="PAT-CN2024100881-REV3",
            edition_label="EXAMINATION_REVISED_B2",
            effective_from="2025-10-01T00:00:00Z",
            effective_until=None,
            body_text="【权利要求1】修订版B2：双层包覆后循环寿命提升至1000次。",
            supersede_edition_id="PAT-CN2024100881-REV2",
            supersede_expected_lock_version=1,
        )
        self.assertEqual(res.action, "REGISTERED")
        old_ed = self.service.get_edition("PAT-CN2024100881-REV2")
        assert old_ed is not None
        self.assertEqual(old_ed.status, "SUPERSEDED")
        self.assertEqual(old_ed.effective_until, "2025-10-01T00:00:00Z")
        self.assertEqual(old_ed.lock_version, 2)

        snap = self.service.resolve_active_editions(["PAT-CN2024100881"], as_of="2025-11-01T00:00:00Z")
        self.assertEqual([ed.edition_id for ed in snap.active_editions], ["PAT-CN2024100881-REV3"])

    def test_optimistic_lock_rejects_stale_revision_and_invalidation(self) -> None:
        """TRAP-26: stale expected_lock_version cannot overwrite a newer revision or invalidation."""
        rev1 = self.service.revise_edition(
            edition_id="PAT-CN2024101542-REV1",
            expected_lock_version=1,
            new_body_text="【权利要求1】修订后的硫化物固态电解质耐湿参数。",
            reason="office_action_response_1",
        )
        self.assertEqual(rev1.new_lock_version, 2)

        with self.assertRaises(EditionOptimisticLockError) as ctx:
            self.service.revise_edition(
                edition_id="PAT-CN2024101542-REV1",
                expected_lock_version=1,
                new_body_text="【权利要求1】陈旧写入内容不应落库。",
                reason="stale_write",
            )
        self.assertEqual(ctx.exception.actual_version, 2)
        current = self.service.get_edition("PAT-CN2024101542-REV1")
        assert current is not None
        self.assertIn("修订后的硫化物固态电解质", current.body_text)

    def test_invalidation_blocks_edition_in_realtime_and_purges_cache(self) -> None:
        """TRAP-54: invalidating an edition bumps version_epoch, writes tombstone, and purges cache."""
        acl_ep, ver_ep = self.db.get_epochs()
        self.db.put_cache_entry(
            cache_key="CACHE-PRE-INV",
            examiner_id="EXM-CHEM-01",
            query_hash="Q-H1",
            acl_epoch=acl_ep,
            version_epoch=ver_ep,
            config_digest="CFG-H1",
            payload={"status_code": "OK", "hits": []},
        )
        inv = self.service.invalidate_edition(
            edition_id="PAT-CN2024101542-REV1",
            expected_lock_version=1,
            reason="applicant_withdrawal",
            target_status="WITHDRAWN",
        )
        self.assertEqual(inv.new_version_epoch, ver_ep + 1)
        self.assertEqual(inv.purged_cache_entries, 1)

        snap = self.service.resolve_active_editions(["PAT-CN2024101542"], as_of="2025-08-15T12:00:00Z")
        self.assertEqual(snap.status_code, "NO_ACTIVE_EDITIONS")
        self.assertEqual(snap.active_editions, ())
        self.assertEqual(len(snap.blocked_editions), 1)
        self.assertEqual(snap.blocked_editions[0].edition_id, "PAT-CN2024101542-REV1")

    def test_point_in_time_window_filtering_intercepts_pre_effective_queries(self) -> None:
        """Queries dated before effective_from receive NO_ACTIVE_EDITIONS and blocked records."""
        snap = self.service.resolve_active_editions(
            ["PAT-CN2024100881"],
            as_of="2023-01-01T00:00:00Z",
        )
        self.assertEqual(snap.status_code, "NO_ACTIVE_EDITIONS")
        self.assertEqual(len(snap.active_editions), 0)
        self.assertGreaterEqual(len(snap.blocked_editions), 2)

    def test_invalid_window_order_rejected_before_write(self) -> None:
        """An edition with effective_until <= effective_from must be rejected immediately."""
        with self.assertRaises(ValueError):
            self.service.register_edition(
                doc_id="PAT-CN2024102209",
                edition_id="PAT-CN2024102209-BADWIN",
                edition_label="BAD_WINDOW",
                effective_from="2026-06-01T00:00:00Z",
                effective_until="2026-05-01T00:00:00Z",
                body_text="【权利要求1】倒挂时间窗测试。",
            )


if __name__ == "__main__":
    unittest.main()
