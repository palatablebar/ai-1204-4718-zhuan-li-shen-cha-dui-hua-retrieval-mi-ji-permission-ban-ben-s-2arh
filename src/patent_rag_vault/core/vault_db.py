"""SQLite WAL state vault for patent editions, ACL clearances, tombstones, cache, and receipts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_policy_config(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime policy configuration JSON from disk with safe defaults."""
    default_policy: dict[str, Any] = {
        "policy_version": "2026.12.01",
        "chunker": {
            "max_chunk_chars": 260,
            "overlap_sentences": 1,
            "preserve_exact_codepoint_offsets": True,
        },
        "rewriter": {
            "max_history_turns": 6,
            "enable_ipc_expansion": True,
            "strict_batch_invariance": True,
        },
        "retrieval": {
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "rrf_k": 60,
            "lexical_weight": 0.55,
            "vector_weight": 0.45,
            "quantile_blend": 0.25,
            "top_k": 5,
            "lineage_bridge_enabled": True,
            "lineage_bridge_weight": 0.35,
        },
        "calibration": {
            "default_temperature": 2.15,
            "ece_bins": 10,
            "refusal_confidence_threshold": 0.52,
            "min_term_coverage": 0.22,
            "max_citations": 3,
            "evidence_context_chunks": 6,
            "include_lineage_ancestor_citations": True,
            "max_lineage_companions": 4,
        },
        "security": {
            "security_levels": {
                "0": "PUBLIC",
                "1": "INTERNAL",
                "2": "CONFIDENTIAL",
                "3": "SECRET",
            },
            "enforce_pre_filter": True,
            "reject_stale_cache_on_epoch_drift": True,
        },
    }
    if policy_path is None:
        return default_policy
    path = Path(policy_path)
    if not path.is_file():
        return default_policy
    loaded = json.loads(path.read_text(encoding="utf-8"))
    for section, value in loaded.items():
        if isinstance(value, dict) and isinstance(default_policy.get(section), dict):
            merged = dict(default_policy[section])
            merged.update(value)
            default_policy[section] = merged
        else:
            default_policy[section] = value
    return default_policy


class VaultDB:
    """Thread-safe SQLite WAL persistence layer coordinating ACL and edition versions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = NORMAL;")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS state_epochs (
                    scope TEXT PRIMARY KEY,
                    epoch INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS patent_documents (
                    doc_id TEXT PRIMARY KEY,
                    application_no TEXT NOT NULL,
                    title TEXT NOT NULL,
                    ipc_class TEXT NOT NULL,
                    department_code TEXT NOT NULL,
                    security_level INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS patent_editions (
                    edition_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    edition_label TEXT NOT NULL,
                    effective_from TEXT NOT NULL,
                    effective_until TEXT,
                    status TEXT NOT NULL,
                    lock_version INTEGER NOT NULL DEFAULT 1,
                    content_sha256 TEXT NOT NULL,
                    body_text TEXT NOT NULL,
                    invalidated_reason TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES patent_documents(doc_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS examiner_acl_grants (
                    grant_id TEXT PRIMARY KEY,
                    examiner_id TEXT UNIQUE NOT NULL,
                    department_code TEXT NOT NULL,
                    max_security_level INTEGER NOT NULL,
                    ipc_scopes_json TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    lock_version INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS invalidation_tombstones (
                    tombstone_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL,
                    lock_version INTEGER NOT NULL,
                    epoch INTEGER NOT NULL,
                    recorded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS retrieval_cache (
                    cache_key TEXT PRIMARY KEY,
                    examiner_id TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    acl_epoch INTEGER NOT NULL,
                    version_epoch INTEGER NOT NULL,
                    config_digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tribunal_docket (
                    receipt_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    examiner_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    rewritten_query TEXT NOT NULL,
                    status_code TEXT NOT NULL,
                    answer_status TEXT NOT NULL,
                    acl_epoch INTEGER NOT NULL,
                    version_epoch INTEGER NOT NULL,
                    citations_json TEXT NOT NULL,
                    blocked_docs_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_editions_doc_status
                    ON patent_editions(doc_id, status);
                CREATE INDEX IF NOT EXISTS idx_cache_lookup
                    ON retrieval_cache(examiner_id, query_hash, config_digest);
                CREATE INDEX IF NOT EXISTS idx_tombstones_target
                    ON invalidation_tombstones(target_type, target_id);
                """
            )
            now = utc_now_iso()
            self._conn.execute(
                "INSERT OR IGNORE INTO state_epochs(scope, epoch, updated_at) VALUES (?, ?, ?)",
                ("acl_epoch", 1, now),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO state_epochs(scope, epoch, updated_at) VALUES (?, ?, ?)",
                ("version_epoch", 1, now),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def get_epochs(self) -> tuple[int, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT scope, epoch FROM state_epochs WHERE scope IN ('acl_epoch', 'version_epoch')"
            ).fetchall()
            mapping = {str(row["scope"]): int(row["epoch"]) for row in rows}
            return mapping.get("acl_epoch", 1), mapping.get("version_epoch", 1)

    def bump_epoch(self, scope: str) -> int:
        if scope not in {"acl_epoch", "version_epoch"}:
            raise ValueError(f"Unsupported epoch scope: {scope}")
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE state_epochs SET epoch = epoch + 1, updated_at = ? WHERE scope = ?",
                    (now, scope),
                )
                row = self._conn.execute(
                    "SELECT epoch FROM state_epochs WHERE scope = ?",
                    (scope,),
                ).fetchone()
                new_epoch = int(row["epoch"]) if row else 1
                self._conn.execute("COMMIT")
                return new_epoch
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def upsert_document(
        self,
        doc_id: str,
        application_no: str,
        title: str,
        ipc_class: str,
        department_code: str,
        security_level: int,
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO patent_documents(
                    doc_id, application_no, title, ipc_class, department_code, security_level, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    application_no = excluded.application_no,
                    title = excluded.title,
                    ipc_class = excluded.ipc_class,
                    department_code = excluded.department_code,
                    security_level = excluded.security_level
                """,
                (doc_id, application_no, title, ipc_class, department_code, int(security_level), now),
            )

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM patent_documents ORDER BY doc_id ASC"
            ).fetchall()
            return [dict(row) for row in rows]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM patent_documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            return dict(row) if row else None

    def insert_edition(
        self,
        edition_id: str,
        doc_id: str,
        edition_label: str,
        effective_from: str,
        effective_until: str | None,
        status: str,
        body_text: str,
        lock_version: int = 1,
        invalidated_reason: str = "",
    ) -> None:
        digest = hashlib.sha256(body_text.encode("utf-8")).hexdigest()
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO patent_editions(
                    edition_id, doc_id, edition_label, effective_from, effective_until,
                    status, lock_version, content_sha256, body_text, invalidated_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edition_id,
                    doc_id,
                    edition_label,
                    effective_from,
                    effective_until,
                    status,
                    int(lock_version),
                    digest,
                    body_text,
                    invalidated_reason,
                    now,
                ),
            )

    def get_edition(self, edition_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM patent_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_editions(self, doc_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if doc_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM patent_editions ORDER BY doc_id ASC, effective_from ASC, edition_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM patent_editions WHERE doc_id = ? ORDER BY effective_from ASC, edition_id ASC",
                    (doc_id,),
                ).fetchall()
            return [dict(row) for row in rows]

    def update_edition_with_lock(
        self,
        edition_id: str,
        expected_lock_version: int,
        *,
        status: str | None = None,
        body_text: str | None = None,
        effective_until: str | None = None,
        update_effective_until: bool = False,
        invalidated_reason: str | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._conn.execute(
                    "SELECT * FROM patent_editions WHERE edition_id = ?",
                    (edition_id,),
                ).fetchone()
                if current is None:
                    self._conn.execute("ROLLBACK")
                    return False, None
                new_status = status if status is not None else str(current["status"])
                new_body = body_text if body_text is not None else str(current["body_text"])
                new_until = effective_until if update_effective_until else current["effective_until"]
                new_reason = (
                    invalidated_reason
                    if invalidated_reason is not None
                    else str(current["invalidated_reason"])
                )
                digest = hashlib.sha256(new_body.encode("utf-8")).hexdigest()
                cursor = self._conn.execute(
                    """
                    UPDATE patent_editions
                    SET status = ?,
                        body_text = ?,
                        effective_until = ?,
                        content_sha256 = ?,
                        invalidated_reason = ?,
                        lock_version = lock_version + 1,
                        updated_at = ?
                    WHERE edition_id = ? AND lock_version = ?
                    """,
                    (
                        new_status,
                        new_body,
                        new_until,
                        digest,
                        new_reason,
                        now,
                        edition_id,
                        int(expected_lock_version),
                    ),
                )
                if cursor.rowcount == 0:
                    latest = self._conn.execute(
                        "SELECT * FROM patent_editions WHERE edition_id = ?",
                        (edition_id,),
                    ).fetchone()
                    self._conn.execute("ROLLBACK")
                    return False, dict(latest) if latest else None
                updated = self._conn.execute(
                    "SELECT * FROM patent_editions WHERE edition_id = ?",
                    (edition_id,),
                ).fetchone()
                self._conn.execute("COMMIT")
                return True, dict(updated) if updated else None
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def upsert_acl_grant(
        self,
        grant_id: str,
        examiner_id: str,
        department_code: str,
        max_security_level: int,
        ipc_scopes: list[str],
        active: bool = True,
        lock_version: int = 1,
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO examiner_acl_grants(
                    grant_id, examiner_id, department_code, max_security_level,
                    ipc_scopes_json, active, lock_version, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(examiner_id) DO UPDATE SET
                    grant_id = excluded.grant_id,
                    department_code = excluded.department_code,
                    max_security_level = excluded.max_security_level,
                    ipc_scopes_json = excluded.ipc_scopes_json,
                    active = excluded.active,
                    lock_version = excluded.lock_version,
                    updated_at = excluded.updated_at
                """,
                (
                    grant_id,
                    examiner_id,
                    department_code,
                    int(max_security_level),
                    json.dumps(sorted(set(ipc_scopes)), ensure_ascii=False),
                    1 if active else 0,
                    int(lock_version),
                    now,
                ),
            )

    def get_acl_grant(self, examiner_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM examiner_acl_grants WHERE examiner_id = ?",
                (examiner_id,),
            ).fetchone()
            if row is None:
                return None
            record = dict(row)
            record["ipc_scopes"] = json.loads(record["ipc_scopes_json"])
            record["active"] = bool(record["active"])
            return record

    def update_acl_grant_with_lock(
        self,
        examiner_id: str,
        expected_lock_version: int,
        *,
        department_code: str | None = None,
        max_security_level: int | None = None,
        ipc_scopes: list[str] | None = None,
        active: bool | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._conn.execute(
                    "SELECT * FROM examiner_acl_grants WHERE examiner_id = ?",
                    (examiner_id,),
                ).fetchone()
                if current is None:
                    self._conn.execute("ROLLBACK")
                    return False, None
                new_dept = department_code if department_code is not None else str(current["department_code"])
                new_sec = (
                    int(max_security_level)
                    if max_security_level is not None
                    else int(current["max_security_level"])
                )
                new_scopes = (
                    json.dumps(sorted(set(ipc_scopes)), ensure_ascii=False)
                    if ipc_scopes is not None
                    else str(current["ipc_scopes_json"])
                )
                new_active = (1 if active else 0) if active is not None else int(current["active"])
                cursor = self._conn.execute(
                    """
                    UPDATE examiner_acl_grants
                    SET department_code = ?,
                        max_security_level = ?,
                        ipc_scopes_json = ?,
                        active = ?,
                        lock_version = lock_version + 1,
                        updated_at = ?
                    WHERE examiner_id = ? AND lock_version = ?
                    """,
                    (
                        new_dept,
                        new_sec,
                        new_scopes,
                        new_active,
                        now,
                        examiner_id,
                        int(expected_lock_version),
                    ),
                )
                if cursor.rowcount == 0:
                    latest = self._conn.execute(
                        "SELECT * FROM examiner_acl_grants WHERE examiner_id = ?",
                        (examiner_id,),
                    ).fetchone()
                    self._conn.execute("ROLLBACK")
                    if latest is None:
                        return False, None
                    out = dict(latest)
                    out["ipc_scopes"] = json.loads(out["ipc_scopes_json"])
                    out["active"] = bool(out["active"])
                    return False, out
                updated = self._conn.execute(
                    "SELECT * FROM examiner_acl_grants WHERE examiner_id = ?",
                    (examiner_id,),
                ).fetchone()
                self._conn.execute("COMMIT")
                out = dict(updated)
                out["ipc_scopes"] = json.loads(out["ipc_scopes_json"])
                out["active"] = bool(out["active"])
                return True, out
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_tombstone(
        self,
        target_type: str,
        target_id: str,
        doc_id: str,
        reason: str,
        lock_version: int,
        epoch: int,
    ) -> int:
        now = utc_now_iso()
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO invalidation_tombstones(
                    target_type, target_id, doc_id, reason, lock_version, epoch, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (target_type, target_id, doc_id, reason, int(lock_version), int(epoch), now),
            )
            return int(cursor.lastrowid or 0)

    def list_tombstones(self, target_type: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if target_type is None:
                rows = self._conn.execute(
                    "SELECT * FROM invalidation_tombstones ORDER BY tombstone_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM invalidation_tombstones WHERE target_type = ? ORDER BY tombstone_id ASC",
                    (target_type,),
                ).fetchall()
            return [dict(row) for row in rows]

    def get_cache_entries_for_query(
        self,
        examiner_id: str,
        query_hash: str,
        config_digest: str,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM retrieval_cache
                WHERE examiner_id = ? AND query_hash = ? AND config_digest = ?
                ORDER BY created_at DESC
                """,
                (examiner_id, query_hash, config_digest),
            ).fetchall()
            return [dict(row) for row in rows]

    def put_cache_entry(
        self,
        cache_key: str,
        examiner_id: str,
        query_hash: str,
        acl_epoch: int,
        version_epoch: int,
        config_digest: str,
        payload: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO retrieval_cache(
                    cache_key, examiner_id, query_hash, acl_epoch, version_epoch,
                    config_digest, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    examiner_id,
                    query_hash,
                    int(acl_epoch),
                    int(version_epoch),
                    config_digest,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )

    def purge_stale_cache(
        self,
        *,
        min_acl_epoch: int | None = None,
        min_version_epoch: int | None = None,
        examiner_id: str | None = None,
    ) -> int:
        with self._lock:
            conditions: list[str] = []
            params: list[Any] = []
            if min_acl_epoch is not None:
                conditions.append("acl_epoch < ?")
                params.append(int(min_acl_epoch))
            if min_version_epoch is not None:
                conditions.append("version_epoch < ?")
                params.append(int(min_version_epoch))
            if not conditions:
                return 0
            clause = "(" + " OR ".join(conditions) + ")"
            if examiner_id is not None:
                clause = f"{clause} AND examiner_id = ?"
                params.append(examiner_id)
            cursor = self._conn.execute(f"DELETE FROM retrieval_cache WHERE {clause}", params)
            return int(cursor.rowcount)

    def delete_cache_key(self, cache_key: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM retrieval_cache WHERE cache_key = ?", (cache_key,))

    def save_tribunal_receipt(
        self,
        receipt_id: str,
        session_id: str,
        examiner_id: str,
        turn_index: int,
        rewritten_query: str,
        status_code: str,
        answer_status: str,
        acl_epoch: int,
        version_epoch: int,
        citations: list[dict[str, Any]],
        blocked_docs: list[dict[str, Any]],
        payload: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO tribunal_docket(
                    receipt_id, session_id, examiner_id, turn_index, rewritten_query,
                    status_code, answer_status, acl_epoch, version_epoch,
                    citations_json, blocked_docs_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    session_id,
                    examiner_id,
                    int(turn_index),
                    rewritten_query,
                    status_code,
                    answer_status,
                    int(acl_epoch),
                    int(version_epoch),
                    json.dumps(citations, ensure_ascii=False),
                    json.dumps(blocked_docs, ensure_ascii=False),
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )

    def list_tribunal_receipts(self, session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if session_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM tribunal_docket ORDER BY created_at DESC, receipt_id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM tribunal_docket
                    WHERE session_id = ?
                    ORDER BY turn_index ASC, created_at ASC
                    LIMIT ?
                    """,
                    (session_id, int(limit)),
                ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["citations"] = json.loads(item["citations_json"])
                item["blocked_docs"] = json.loads(item["blocked_docs_json"])
                item["payload"] = json.loads(item["payload_json"])
                results.append(item)
            return results

    def seed_from_baseline_file(self, baseline_path: str | Path) -> dict[str, int]:
        """Seed patent documents, editions, and examiner grants from a JSON fixture."""
        data = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        doc_count = 0
        edition_count = 0
        grant_count = 0
        for grant in data.get("examiner_grants", []):
            self.upsert_acl_grant(
                grant_id=grant["grant_id"],
                examiner_id=grant["examiner_id"],
                department_code=grant["department_code"],
                max_security_level=int(grant["max_security_level"]),
                ipc_scopes=list(grant.get("ipc_scopes", [])),
                active=bool(grant.get("active", True)),
                lock_version=int(grant.get("lock_version", 1)),
            )
            grant_count += 1
        for doc in data.get("patent_documents", []):
            self.upsert_document(
                doc_id=doc["doc_id"],
                application_no=doc["application_no"],
                title=doc["title"],
                ipc_class=doc["ipc_class"],
                department_code=doc["department_code"],
                security_level=int(doc["security_level"]),
            )
            doc_count += 1
            for edition in doc.get("editions", []):
                self.insert_edition(
                    edition_id=edition["edition_id"],
                    doc_id=doc["doc_id"],
                    edition_label=edition["edition_label"],
                    effective_from=edition["effective_from"],
                    effective_until=edition.get("effective_until"),
                    status=edition["status"],
                    body_text=edition["body_text"],
                    lock_version=int(edition.get("lock_version", 1)),
                    invalidated_reason=edition.get("invalidated_reason", ""),
                )
                edition_count += 1
        return {
            "documents": doc_count,
            "editions": edition_count,
            "grants": grant_count,
        }
