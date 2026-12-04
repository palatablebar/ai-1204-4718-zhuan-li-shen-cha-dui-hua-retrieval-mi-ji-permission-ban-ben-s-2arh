"""Pure-stdlib ThreadingHTTPServer API for patent examination RAG and version governance."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from patent_rag_vault.acl_pre_filter.contracts import AclOptimisticLockError
from patent_rag_vault.core.vault_db import VaultDB, utc_now_iso
from patent_rag_vault.rag_tribunal.contracts import TribunalQueryRequest
from patent_rag_vault.rag_tribunal.service import RagTribunalService
from patent_rag_vault.turn_rewriter.contracts import DialogueTurn
from patent_rag_vault.version_invalidator.contracts import (
    EditionOptimisticLockError,
    WindowOverlapConflict,
)

ROUTE_MANIFEST: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL epoch check"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "GET", "path": "/api/audit", "summary": "Tribunal docket compliance audit summary"},
    {"method": "GET", "path": "/api/editions", "summary": "List stored patent editions and lock versions"},
    {"method": "GET", "path": "/api/tombstones", "summary": "List edition and ACL invalidation tombstones"},
    {"method": "POST", "path": "/api/ask", "summary": "Execute single-turn or multi-turn patent RAG query"},
    {"method": "POST", "path": "/api/ask/batch", "summary": "Execute batch patent RAG queries with invariant ranking"},
    {"method": "POST", "path": "/api/editions/register", "summary": "Register new patent edition with overlap guard"},
    {"method": "POST", "path": "/api/editions/invalidate", "summary": "Invalidate patent edition with optimistic lock"},
    {"method": "POST", "path": "/api/acl/revoke", "summary": "Revoke examiner ACL clearance with optimistic lock"},
]


def _parse_query_request(payload: dict[str, Any]) -> TribunalQueryRequest:
    raw_history = payload.get("history") or []
    turns = tuple(
        DialogueTurn(role=str(item.get("role", "examiner")), text=str(item.get("text", "")))
        for item in raw_history
    )
    return TribunalQueryRequest(
        session_id=str(payload.get("session_id", "HTTP-SESSION")),
        examiner_id=str(payload["examiner_id"]),
        current_query=str(payload["current_query"]),
        as_of=str(payload.get("as_of") or utc_now_iso()),
        history=turns,
        turn_index=int(payload.get("turn_index", 1)),
        use_cache=bool(payload.get("use_cache", True)),
    )


def dispatch_request(
    tribunal: RagTribunalService,
    method: str,
    raw_path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP route dispatcher usable by both ThreadingHTTPServer and direct unit tests."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    verb = method.upper()
    data = body or {}

    if verb == "GET" and path == "/healthz":
        acl_epoch, version_epoch = tribunal.vault_db.get_epochs()
        return HTTPStatus.OK, {
            "status": "ok",
            "service": "patent_rag_vault",
            "journal_mode": tribunal.vault_db.get_journal_mode(),
            "acl_epoch": acl_epoch,
            "version_epoch": version_epoch,
        }

    if verb == "GET" and path == "/routes":
        return HTTPStatus.OK, {"routes": ROUTE_MANIFEST}

    if verb == "GET" and path == "/api/audit":
        return HTTPStatus.OK, tribunal.audit_docket().to_dict()

    if verb == "GET" and path == "/api/editions":
        editions = [
            {
                "edition_id": row["edition_id"],
                "doc_id": row["doc_id"],
                "edition_label": row["edition_label"],
                "effective_from": row["effective_from"],
                "effective_until": row["effective_until"],
                "status": row["status"],
                "lock_version": row["lock_version"],
            }
            for row in tribunal.vault_db.list_editions()
        ]
        return HTTPStatus.OK, {"editions": editions}

    if verb == "GET" and path == "/api/tombstones":
        return HTTPStatus.OK, {"tombstones": tribunal.vault_db.list_tombstones()}

    try:
        if verb == "POST" and path == "/api/ask":
            req = _parse_query_request(data)
            receipt = tribunal.examine_turn(req)
            return HTTPStatus.OK, receipt.to_dict()

        if verb == "POST" and path == "/api/ask/batch":
            items = data.get("requests")
            if not isinstance(items, list):
                return HTTPStatus.BAD_REQUEST, {"error": "requests must be a JSON list"}
            reqs = [_parse_query_request(item) for item in items]
            receipts = tribunal.examine_batch(reqs)
            return HTTPStatus.OK, {"count": len(receipts), "receipts": [r.to_dict() for r in receipts]}

        if verb == "POST" and path == "/api/editions/register":
            result = tribunal.version_invalidator.register_edition(
                doc_id=str(data["doc_id"]),
                edition_id=str(data["edition_id"]),
                edition_label=str(data["edition_label"]),
                effective_from=str(data["effective_from"]),
                effective_until=data.get("effective_until"),
                body_text=str(data["body_text"]),
                status=str(data.get("status", "ACTIVE")),
                supersede_edition_id=data.get("supersede_edition_id"),
                supersede_expected_lock_version=(
                    int(data["supersede_expected_lock_version"])
                    if data.get("supersede_expected_lock_version") is not None
                    else None
                ),
            )
            return HTTPStatus.CREATED, result.to_dict()

        if verb == "POST" and path == "/api/editions/invalidate":
            report = tribunal.invalidate_edition_and_propagate(
                edition_id=str(data["edition_id"]),
                expected_lock_version=int(data["expected_lock_version"]),
                reason=str(data.get("reason", "api_invalidation")),
                target_status=str(data.get("target_status", "INVALIDATED")),
            )
            return HTTPStatus.OK, report.to_dict()

        if verb == "POST" and path == "/api/acl/revoke":
            report = tribunal.revoke_acl_and_propagate(
                examiner_id=str(data["examiner_id"]),
                expected_lock_version=int(data["expected_lock_version"]),
                reason=str(data.get("reason", "api_acl_revocation")),
            )
            return HTTPStatus.OK, report.to_dict()

    except KeyError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": "MISSING_FIELD", "field": str(exc)}
    except WindowOverlapConflict as exc:
        return HTTPStatus.CONFLICT, {
            "error": "WINDOW_OVERLAP_CONFLICT",
            "doc_id": exc.doc_id,
            "conflicting_edition_ids": list(exc.conflicting_edition_ids),
            "detail": str(exc),
        }
    except (EditionOptimisticLockError, AclOptimisticLockError) as exc:
        return HTTPStatus.CONFLICT, {
            "error": "OPTIMISTIC_LOCK_CONFLICT",
            "detail": str(exc),
        }
    except ValueError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": "VALIDATION_ERROR", "detail": str(exc)}

    return HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path}


def make_handler(tribunal: RagTribunalService) -> type[BaseHTTPRequestHandler]:
    """Bind a RagTribunalService instance to a BaseHTTPRequestHandler subclass."""

    class PatentVaultHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = dispatch_request(tribunal, "GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed_body, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
                    return
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return
            status, payload = dispatch_request(tribunal, "POST", self.path, parsed_body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return PatentVaultHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
    policy_path: str | None = None,
    corpus_path: str | None = None,
) -> tuple[ThreadingHTTPServer, RagTribunalService]:
    """Initialize SQLite WAL storage, seed baseline corpus if empty, and build HTTP server."""
    project_root = Path(__file__).resolve().parents[2]
    resolved_db = db_path or os.environ.get("VAULT_DB_PATH", str(project_root / "data" / "patent_vault.sqlite3"))
    resolved_policy = policy_path or os.environ.get("VAULT_POLICY_PATH", str(project_root / "configs" / "vault_policy.json"))
    resolved_corpus = (
        corpus_path
        or os.environ.get("VAULT_CORPUS_PATH")
        or str(project_root / "sample_data" / "patent_corpus_baseline.json")
    )

    vault_db = VaultDB(resolved_db)
    corpus_file = Path(resolved_corpus)
    if corpus_file.is_file() and not vault_db.list_documents():
        vault_db.seed_from_baseline_file(corpus_file)
    tribunal = RagTribunalService.from_vault_and_policy(vault_db=vault_db, policy_path=resolved_policy)

    rev_file = project_root / "sample_data" / "edition_revocation_pack.json"
    if rev_file.is_file():
        rev_data = json.loads(rev_file.read_text(encoding="utf-8"))
        if rev_data.get("calibration_validation_pairs"):
            tribunal.calibrate_grounder(rev_data["calibration_validation_pairs"])

    server = ThreadingHTTPServer((host, int(port)), make_handler(tribunal))
    return server, tribunal


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run patent_rag_vault HTTP API server")
    parser.add_argument("--host", default=os.environ.get("VAULT_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("VAULT_PORT", "8000")))
    parser.add_argument("--db", default=None)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--corpus", default=None, help="Seed corpus JSON when the DB is empty")
    args = parser.parse_args(argv)

    server, tribunal = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        policy_path=args.policy,
        corpus_path=args.corpus,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        tribunal.vault_db.close()


if __name__ == "__main__":
    main()
