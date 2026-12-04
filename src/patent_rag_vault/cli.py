"""Command-line interface for the patent examination RAG vault and invalidation engine."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from patent_rag_vault.acl_pre_filter.contracts import AclOptimisticLockError
from patent_rag_vault.core.vault_db import VaultDB, utc_now_iso
from patent_rag_vault.rag_tribunal.contracts import TribunalQueryRequest
from patent_rag_vault.rag_tribunal.service import RagTribunalService
from patent_rag_vault.turn_rewriter.contracts import DialogueTurn
from patent_rag_vault.version_invalidator.contracts import (
    EditionOptimisticLockError,
    WindowOverlapConflict,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_policy_path() -> Path:
    return _project_root() / "configs" / "vault_policy.json"


def _sample_file(name: str) -> Path:
    return _project_root() / "sample_data" / name


def _build_tribunal(
    db_path: str,
    policy_path: str | None = None,
    seed: bool = False,
    corpus_path: str | Path | None = None,
) -> RagTribunalService:
    vault_db = VaultDB(db_path)
    if seed and not vault_db.list_documents():
        seed_file = Path(corpus_path) if corpus_path else _sample_file("patent_corpus_baseline.json")
        vault_db.seed_from_baseline_file(seed_file)
    return RagTribunalService.from_vault_and_policy(
        vault_db=vault_db,
        policy_path=policy_path or _default_policy_path(),
    )


def run_demo_scenario(db_path: str | None = None) -> dict[str, Any]:
    """Run clean multi-turn examination demo with calibration, caching, and live propagation."""
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None:
        tmp_dir = tempfile.TemporaryDirectory(prefix="patent_vault_demo_")
        effective_db = str(Path(tmp_dir.name) / "demo_vault.sqlite3")
    else:
        effective_db = db_path

    tribunal = _build_tribunal(effective_db, seed=True)
    try:
        rev_pack = json.loads(_sample_file("edition_revocation_pack.json").read_text(encoding="utf-8"))
        dialogues = json.loads(_sample_file("examiner_dialogues_degraded.json").read_text(encoding="utf-8"))

        cal_report = tribunal.calibrate_grounder(rev_pack["calibration_validation_pairs"])

        requests = [
            TribunalQueryRequest(
                session_id=item["session_id"],
                examiner_id=item["examiner_id"],
                current_query=item["current_query"],
                as_of=item["as_of"],
                history=tuple(
                    DialogueTurn(role=h["role"], text=h["text"]) for h in item.get("history", [])
                ),
                turn_index=idx + 1,
                use_cache=True,
            )
            for idx, item in enumerate(dialogues["clean_dialogues"])
        ]

        batch_invariant = tribunal.verify_end_to_end_batch_invariance(requests)
        first_pass = [tribunal.examine_turn(req) for req in requests]
        cached_repeat = tribunal.examine_turn(requests[1])

        # Propagate edition invalidation on PAT-CN2024101542-REV1 and re-query
        inv_cfg = rev_pack["edition_invalidations"][0]
        inv_report = tribunal.invalidate_edition_and_propagate(
            edition_id=inv_cfg["edition_id"],
            expected_lock_version=int(inv_cfg["expected_lock_version"]),
            reason=inv_cfg["reason"],
            target_status="WITHDRAWN",
        )
        post_invalidation = tribunal.examine_turn(requests[1])

        # Propagate ACL revocation on EXM-SEMI-02 and re-query
        acl_cfg = rev_pack["acl_revocations"][0]
        acl_report = tribunal.revoke_acl_and_propagate(
            examiner_id=acl_cfg["examiner_id"],
            expected_lock_version=int(acl_cfg["expected_lock_version"]),
            reason=acl_cfg["reason"],
        )
        post_revocation = tribunal.examine_turn(requests[2])

        audit = tribunal.audit_docket()
        return {
            "mode": "demo",
            "journal_mode": tribunal.vault_db.get_journal_mode(),
            "calibration": cal_report,
            "batch_invariance_verified": batch_invariant,
            "initial_turn_statuses": [
                {
                    "session_id": rcp.session_id,
                    "answer_status": rcp.answer_status,
                    "cache_status": rcp.cache_status,
                    "citation_count": len(rcp.citations),
                    "all_offsets_verified": rcp.all_offsets_verified,
                    "calibrated_confidence": round(rcp.calibrated_confidence, 4),
                }
                for rcp in first_pass
            ],
            "cached_repeat_status": cached_repeat.cache_status,
            "edition_invalidation": inv_report.to_dict(),
            "post_invalidation_answer_status": post_invalidation.answer_status,
            "acl_revocation": acl_report.to_dict(),
            "post_revocation_answer_status": post_revocation.answer_status,
            "audit_summary": audit.to_dict(),
        }
    finally:
        tribunal.vault_db.close()
        if tmp_dir is not None:
            tmp_dir.cleanup()


def run_degraded_scenario(db_path: str | None = None) -> dict[str, Any]:
    """Run dirty/degraded scenarios: ACL denial, OOD refusal, overlap conflict, stale lock."""
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None:
        tmp_dir = tempfile.TemporaryDirectory(prefix="patent_vault_degraded_")
        effective_db = str(Path(tmp_dir.name) / "degraded_vault.sqlite3")
    else:
        effective_db = db_path

    tribunal = _build_tribunal(effective_db, seed=True)
    try:
        rev_pack = json.loads(_sample_file("edition_revocation_pack.json").read_text(encoding="utf-8"))
        dialogues = json.loads(_sample_file("examiner_dialogues_degraded.json").read_text(encoding="utf-8"))
        tribunal.calibrate_grounder(rev_pack["calibration_validation_pairs"])

        degraded_outcomes: list[dict[str, Any]] = []
        for idx, item in enumerate(dialogues["degraded_dialogues"], start=1):
            req = TribunalQueryRequest(
                session_id=item["session_id"],
                examiner_id=item["examiner_id"],
                current_query=item["current_query"],
                as_of=item["as_of"],
                history=tuple(
                    DialogueTurn(role=h["role"], text=h["text"]) for h in item.get("history", [])
                ),
                turn_index=idx,
            )
            rcp = tribunal.examine_turn(req)
            degraded_outcomes.append(
                {
                    "case_id": item["case_id"],
                    "acl_status": rcp.acl_status,
                    "retrieval_status": rcp.retrieval_status,
                    "answer_status": rcp.answer_status,
                    "denied_doc_count": len(rcp.denied_docs),
                    "blocked_edition_count": len(rcp.blocked_editions),
                    "refusal_reason": rcp.refusal_reason,
                }
            )

        # Window overlap conflict test (TRAP-25)
        overlap_attempt = rev_pack["window_overlap_conflict_attempt"]
        overlap_blocked = False
        overlap_detail = ""
        try:
            tribunal.version_invalidator.register_edition(
                doc_id=overlap_attempt["doc_id"],
                edition_id=overlap_attempt["edition_id"],
                edition_label=overlap_attempt["edition_label"],
                effective_from=overlap_attempt["effective_from"],
                effective_until=overlap_attempt["effective_until"],
                body_text=overlap_attempt["body_text"],
            )
        except WindowOverlapConflict as exc:
            overlap_blocked = True
            overlap_detail = str(exc)

        # Optimistic lock conflict test (TRAP-26)
        inv_cfg = rev_pack["edition_invalidations"][0]
        tribunal.invalidate_edition_and_propagate(
            edition_id=inv_cfg["edition_id"],
            expected_lock_version=int(inv_cfg["expected_lock_version"]),
            reason=inv_cfg["reason"],
        )
        stale_attempt = rev_pack["stale_lock_conflict_attempt"]
        stale_lock_blocked = False
        stale_lock_detail = ""
        try:
            tribunal.version_invalidator.revise_edition(
                edition_id=stale_attempt["edition_id"],
                expected_lock_version=int(stale_attempt["expected_lock_version"]),
                new_body_text=stale_attempt["new_body_text"],
            )
        except EditionOptimisticLockError as exc:
            stale_lock_blocked = True
            stale_lock_detail = str(exc)

        return {
            "mode": "degraded",
            "degraded_cases": degraded_outcomes,
            "window_overlap_blocked": overlap_blocked,
            "window_overlap_detail": overlap_detail,
            "stale_lock_blocked": stale_lock_blocked,
            "stale_lock_detail": stale_lock_detail,
            "audit_summary": tribunal.audit_docket().to_dict(),
        }
    finally:
        tribunal.vault_db.close()
        if tmp_dir is not None:
            tmp_dir.cleanup()


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for all supported subcommands."""
    parser = argparse.ArgumentParser(
        prog="patent-rag-vault",
        description="Patent examination conversational RAG engine with ACL pre-filter and version invalidation",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run baseline examination workflow with propagation demo")
    p_demo.add_argument("--db", default=None, help="Optional SQLite database file path")

    p_deg = sub.add_parser("degraded", help="Run dirty/degraded ACL, OOD, overlap, and lock scenarios")
    p_deg.add_argument("--db", default=None, help="Optional SQLite database file path")

    p_ask = sub.add_parser("ask", help="Submit a patent examination question")
    p_ask.add_argument("--examiner", required=True, help="Examiner ID")
    p_ask.add_argument("--query", required=True, help="Current question text")
    p_ask.add_argument("--session", default="CLI-SESSION-1", help="Dialogue session ID")
    p_ask.add_argument("--as-of", default="2025-08-15T12:00:00Z", help="Effective timestamp (ISO UTC)")
    p_ask.add_argument("--history-json", default="[]", help="JSON array of prior {role, text} turns")
    p_ask.add_argument("--db", default="data/patent_vault.sqlite3", help="SQLite database file path")
    p_ask.add_argument("--policy", default=None, help="Override vault policy JSON (e.g. tight citation quota)")
    p_ask.add_argument(
        "--corpus",
        default=None,
        help="Seed corpus JSON when the database is empty (defaults to sample_data baseline)",
    )

    p_inv = sub.add_parser("invalidate-edition", help="Invalidate a patent edition with optimistic lock")
    p_inv.add_argument("--edition-id", required=True, help="Target patent edition ID")
    p_inv.add_argument("--expected-lock-version", type=int, required=True, help="Expected lock_version")
    p_inv.add_argument("--reason", default="cli_invalidation", help="Invalidation reason")
    p_inv.add_argument("--status", default="INVALIDATED", help="INVALIDATED or WITHDRAWN")
    p_inv.add_argument("--db", default="data/patent_vault.sqlite3", help="SQLite database file path")

    p_rev = sub.add_parser("revoke-acl", help="Revoke an examiner ACL clearance with optimistic lock")
    p_rev.add_argument("--examiner-id", required=True, help="Target examiner ID")
    p_rev.add_argument("--expected-lock-version", type=int, required=True, help="Expected lock_version")
    p_rev.add_argument("--reason", default="cli_acl_revocation", help="Revocation reason")
    p_rev.add_argument("--db", default="data/patent_vault.sqlite3", help="SQLite database file path")

    p_aud = sub.add_parser("audit", help="Inspect tribunal docket audit summary and tombstones")
    p_aud.add_argument("--db", default="data/patent_vault.sqlite3", help="SQLite database file path")
    p_aud.add_argument("--limit", type=int, default=50, help="Maximum receipts to summarize")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo_scenario(db_path=args.db), ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        print(json.dumps(run_degraded_scenario(db_path=args.db), ensure_ascii=False, indent=2))
        return 0

    tribunal = _build_tribunal(
        args.db,
        policy_path=getattr(args, "policy", None),
        seed=True,
        corpus_path=getattr(args, "corpus", None),
    )
    try:
        if args.command == "ask":
            raw_hist = json.loads(args.history_json)
            turns = tuple(DialogueTurn(role=str(h["role"]), text=str(h["text"])) for h in raw_hist)
            receipt = tribunal.examine_turn(
                TribunalQueryRequest(
                    session_id=args.session,
                    examiner_id=args.examiner,
                    current_query=args.query,
                    as_of=args.as_of or utc_now_iso(),
                    history=turns,
                )
            )
            print(json.dumps(receipt.to_dict(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "invalidate-edition":
            try:
                report = tribunal.invalidate_edition_and_propagate(
                    edition_id=args.edition_id,
                    expected_lock_version=args.expected_lock_version,
                    reason=args.reason,
                    target_status=args.status,
                )
                print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
                return 0
            except EditionOptimisticLockError as exc:
                print(json.dumps({"error": "OPTIMISTIC_LOCK_CONFLICT", "detail": str(exc)}, ensure_ascii=False))
                return 2

        if args.command == "revoke-acl":
            try:
                report = tribunal.revoke_acl_and_propagate(
                    examiner_id=args.examiner_id,
                    expected_lock_version=args.expected_lock_version,
                    reason=args.reason,
                )
                print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
                return 0
            except AclOptimisticLockError as exc:
                print(json.dumps({"error": "OPTIMISTIC_LOCK_CONFLICT", "detail": str(exc)}, ensure_ascii=False))
                return 2

        if args.command == "audit":
            payload = {
                "audit_summary": tribunal.audit_docket(limit=args.limit).to_dict(),
                "tombstones": tribunal.vault_db.list_tombstones(),
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        return 1
    finally:
        tribunal.vault_db.close()


if __name__ == "__main__":
    sys.exit(main())
