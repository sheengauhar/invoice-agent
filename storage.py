import json
import os
import sqlite3
import threading
from datetime import datetime, timezone


def _now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._init()

    def _connect(self):
        c = sqlite3.connect(self.path, timeout=25, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=25000")
        return c

    def _init(self):
        with self._connect() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS tasks (
                principal TEXT NOT NULL, task_id TEXT NOT NULL, task_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(principal, task_id))""")
            c.execute("""CREATE TABLE IF NOT EXISTS messages (
                principal TEXT NOT NULL, message_id TEXT NOT NULL, message_hash TEXT NOT NULL,
                task_id TEXT NOT NULL, task_json TEXT NOT NULL,
                PRIMARY KEY(principal, message_id))""")
            c.execute("""CREATE TABLE IF NOT EXISTS decision_cache (
                cache_key TEXT PRIMARY KEY, proposal_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
            c.execute("""CREATE TABLE IF NOT EXISTS initial_reservations (
                principal TEXT NOT NULL, message_id TEXT NOT NULL, message_hash TEXT NOT NULL,
                status TEXT NOT NULL, owner_token TEXT, lease_until REAL,
                task_json TEXT, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(principal, message_id))""")

    def get_message(self, principal, message_id):
        with self._connect() as c:
            row = c.execute("SELECT message_hash, task_json FROM messages WHERE principal=? AND message_id=?",
                            (principal, message_id)).fetchone()
            return {"message_hash": row["message_hash"], "task": json.loads(row["task_json"])} if row else None

    def create_initial(self, principal, message_id, message_hash, task):
        raw = json.dumps(task, separators=(",", ":"), ensure_ascii=False)
        with self._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                c.execute("INSERT INTO tasks(principal,task_id,task_json) VALUES(?,?,?)",
                          (principal, task["id"], raw))
                c.execute("INSERT INTO messages(principal,message_id,message_hash,task_id,task_json) VALUES(?,?,?,?,?)",
                          (principal, message_id, message_hash, task["id"], raw))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    def reserve_initial(self, principal, message_id, message_hash, owner_token, lease_seconds=180):
        """Reserve an initial message ID before model work; safe across server processes."""
        import time
        with self._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                existing = c.execute(
                    "SELECT message_hash, task_json FROM messages WHERE principal=? AND message_id=?",
                    (principal, message_id),
                ).fetchone()
                if existing:
                    c.execute("COMMIT")
                    if existing["message_hash"] != message_hash:
                        return {"kind": "conflict"}
                    return {"kind": "replay", "task": json.loads(existing["task_json"])}

                row = c.execute(
                    "SELECT message_hash, status, owner_token, lease_until, task_json "
                    "FROM initial_reservations WHERE principal=? AND message_id=?",
                    (principal, message_id),
                ).fetchone()
                now = time.time()
                if row is None:
                    c.execute(
                        "INSERT INTO initial_reservations "
                        "(principal,message_id,message_hash,status,owner_token,lease_until) "
                        "VALUES(?,?,?,'PROCESSING',?,?)",
                        (principal, message_id, message_hash, owner_token, now + lease_seconds),
                    )
                    c.execute("COMMIT")
                    return {"kind": "acquired"}

                if row["message_hash"] != message_hash:
                    c.execute("COMMIT")
                    return {"kind": "conflict"}
                if row["status"] == "DONE" and row["task_json"]:
                    c.execute("COMMIT")
                    return {"kind": "replay", "task": json.loads(row["task_json"])}
                if row["status"] != "PROCESSING" or row["lease_until"] is None or row["lease_until"] <= now:
                    c.execute(
                        "UPDATE initial_reservations SET status='PROCESSING', owner_token=?, "
                        "lease_until=?, updated_at=CURRENT_TIMESTAMP WHERE principal=? AND message_id=?",
                        (owner_token, now + lease_seconds, principal, message_id),
                    )
                    c.execute("COMMIT")
                    return {"kind": "acquired"}
                c.execute("COMMIT")
                return {"kind": "wait"}
            except Exception:
                c.execute("ROLLBACK")
                raise

    def commit_initial(self, principal, message_id, message_hash, task, owner_token):
        """Atomically persist the new task and complete its idempotency reservation."""
        raw = json.dumps(task, separators=(",", ":"), ensure_ascii=False)
        with self._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                row = c.execute(
                    "SELECT message_hash, status, owner_token, task_json FROM initial_reservations "
                    "WHERE principal=? AND message_id=?",
                    (principal, message_id),
                ).fetchone()
                if row is None or row["message_hash"] != message_hash:
                    c.execute("ROLLBACK")
                    return {"kind": "conflict"}
                if row["status"] == "DONE" and row["task_json"]:
                    existing_task = json.loads(row["task_json"])
                    c.execute("COMMIT")
                    return {"kind": "replay", "task": existing_task}
                if row["owner_token"] != owner_token:
                    c.execute("ROLLBACK")
                    existing = c.execute(
                        "SELECT task_json FROM messages WHERE principal=? AND message_id=?",
                        (principal, message_id),
                    ).fetchone()
                    if existing:
                        return {"kind": "replay", "task": json.loads(existing["task_json"])}
                    return {"kind": "conflict"}

                c.execute(
                    "INSERT INTO tasks(principal,task_id,task_json) VALUES(?,?,?)",
                    (principal, task["id"], raw),
                )
                c.execute(
                    "INSERT INTO messages(principal,message_id,message_hash,task_id,task_json) VALUES(?,?,?,?,?)",
                    (principal, message_id, message_hash, task["id"], raw),
                )
                c.execute(
                    "UPDATE initial_reservations SET status='DONE', owner_token=NULL, lease_until=NULL, "
                    "task_json=?, updated_at=CURRENT_TIMESTAMP WHERE principal=? AND message_id=?",
                    (raw, principal, message_id),
                )
                c.execute("COMMIT")
                return {"kind": "created", "task": task}
            except Exception:
                c.execute("ROLLBACK")
                raise

    def release_initial(self, principal, message_id, owner_token):
        """Release only this worker's unfinished reservation after a failed attempt."""
        with self._connect() as c:
            c.execute(
                "DELETE FROM initial_reservations WHERE principal=? AND message_id=? "
                "AND status='PROCESSING' AND owner_token=?",
                (principal, message_id, owner_token),
            )

    def get_task(self, principal, task_id):
        with self._connect() as c:
            row = c.execute("SELECT task_json FROM tasks WHERE principal=? AND task_id=?",
                            (principal, task_id)).fetchone()
            return json.loads(row["task_json"]) if row else None

    def list_tasks(self, principal):
        with self._connect() as c:
            rows = c.execute("SELECT task_json FROM tasks WHERE principal=? ORDER BY created_at DESC",
                             (principal,)).fetchall()
            return [json.loads(r["task_json"]) for r in rows]

    def _save_task(self, c, principal, task):
        raw = json.dumps(task, separators=(",", ":"), ensure_ascii=False)
        c.execute("UPDATE tasks SET task_json=?,updated_at=CURRENT_TIMESTAMP WHERE principal=? AND task_id=?",
                  (raw, principal, task["id"]))
        c.execute("UPDATE messages SET task_json=? WHERE principal=? AND task_id=?",
                  (raw, principal, task["id"]))

    def cancel(self, principal, task_id):
        with self._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                row = c.execute("SELECT task_json FROM tasks WHERE principal=? AND task_id=?",
                                (principal, task_id)).fetchone()
                if not row:
                    c.execute("COMMIT")
                    return {"kind": "not_found"}
                task = json.loads(row["task_json"])
                st = task.get("status", {}).get("state")
                if st in {"TASK_STATE_COMPLETED", "TASK_STATE_CANCELED", "TASK_STATE_FAILED"}:
                    c.execute("COMMIT")
                    return {"kind": "conflict"}
                task["status"] = {"state": "TASK_STATE_CANCELED", "timestamp": _now()}
                self._save_task(c, principal, task)
                c.execute("COMMIT")
                return {"kind": "ok", "task": task}
            except Exception:
                c.execute("ROLLBACK")
                raise

    def complete_from_results(self, principal, task_id, context_id, message, message_id, message_hash, result_data):
        with self._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                # Idempotency must be checked before task state. If two identical
                # continuation requests race, the winner completes the task and
                # the loser must replay that completed task rather than return 409.
                prior = c.execute(
                    "SELECT message_hash, task_json FROM messages WHERE principal=? AND message_id=?",
                    (principal, message_id),
                ).fetchone()
                if prior:
                    c.execute("COMMIT")
                    if prior["message_hash"] == message_hash:
                        return {"kind": "ok", "task": json.loads(prior["task_json"])}
                    return {"kind": "conflict", "code": "IDEMPOTENCY_CONFLICT"}

                row = c.execute("SELECT task_json FROM tasks WHERE principal=? AND task_id=?",
                                (principal, task_id)).fetchone()
                if not row:
                    c.execute("COMMIT")
                    return {"kind": "not_found"}
                task = json.loads(row["task_json"])
                if task.get("contextId") != context_id:
                    c.execute("COMMIT")
                    return {"kind": "invalid"}
                if task.get("status", {}).get("state") != "TASK_STATE_INPUT_REQUIRED":
                    c.execute("COMMIT")
                    return {"kind": "conflict", "code": "TASK_TERMINAL_OR_NOT_INPUT_REQUIRED"}
                # The result continuation must match every proposal exactly and include one result per proposal.
                proposal_data = None
                for artifact in task.get("artifacts", []):
                    for part in artifact.get("parts", []):
                        if part.get("mediaType") == "application/vnd.ga5.invoice-action-proposals+json":
                            proposal_data = part.get("data")
                if not proposal_data or result_data.get("batchId") != task.get("metadata", {}).get("batchId"):
                    c.execute("COMMIT")
                    return {"kind": "invalid"}
                proposals = proposal_data.get("proposals", [])
                by_id = {p.get("packageId"): p for p in proposals}
                results = result_data.get("results")
                if not isinstance(results, list) or len(results) != len(proposals):
                    c.execute("COMMIT")
                    return {"kind": "invalid"}
                result_by_id = {}
                for r in results:
                    if not isinstance(r, dict) or r.get("packageId") in result_by_id:
                        c.execute("COMMIT")
                        return {"kind": "invalid"}
                    result_by_id[r.get("packageId")] = r
                if set(result_by_id) != set(by_id):
                    c.execute("COMMIT")
                    return {"kind": "invalid"}
                executions = []
                for package_id, proposal in by_id.items():
                    r = result_by_id[package_id]
                    if (r.get("actionId") != proposal.get("actionId")
                        or r.get("action") != proposal.get("action")
                        or r.get("outcome") not in {"ACCEPTED", "REJECTED"}
                        or not isinstance(r.get("receiptNonce"), str) or not r.get("receiptNonce")):
                        c.execute("COMMIT")
                        return {"kind": "invalid"}
                    if r["outcome"] == "ACCEPTED":
                        executions.append({
                            "packageId": proposal["packageId"], "actionId": proposal["actionId"],
                            "action": proposal["action"], "receiptNonce": r["receiptNonce"],
                            "facts": proposal["facts"], "evidenceRefs": proposal["evidenceRefs"],
                        })
                task.setdefault("history", []).append(message)
                task.setdefault("artifacts", []).append({
                    "artifactId": __import__("uuid").uuid4().hex,
                    "name": "Invoice action receipts",
                    "parts": [{"mediaType": "application/vnd.ga5.invoice-action-receipts+json",
                               "data": {"batchId": result_data["batchId"], "executions": executions}}],
                })
                task["status"] = {"state": "TASK_STATE_COMPLETED", "timestamp": _now()}
                raw = json.dumps(task, separators=(",", ":"), ensure_ascii=False)
                c.execute("UPDATE tasks SET task_json=?,updated_at=CURRENT_TIMESTAMP WHERE principal=? AND task_id=?",
                          (raw, principal, task_id))
                # Store continuation idempotency mapping atomically with terminal task.
                c.execute("INSERT INTO messages(principal,message_id,message_hash,task_id,task_json) VALUES(?,?,?,?,?)",
                          (principal, message_id, message_hash, task_id, raw))
                c.execute("UPDATE messages SET task_json=? WHERE principal=? AND task_id=?",
                          (raw, principal, task_id))
                c.execute("COMMIT")
                return {"kind": "ok", "task": task}
            except sqlite3.IntegrityError:
                c.execute("ROLLBACK")
                existing = self.get_message(principal, message_id)
                if existing and existing["message_hash"] == message_hash:
                    return {"kind": "ok", "task": existing["task"]}
                return {"kind": "conflict", "code": "IDEMPOTENCY_CONFLICT"}
            except Exception:
                c.execute("ROLLBACK")
                raise

    def get_cached_decision(self, cache_key):
        with self._connect() as c:
            row = c.execute("SELECT proposal_json FROM decision_cache WHERE cache_key=?", (cache_key,)).fetchone()
            return json.loads(row["proposal_json"]) if row else None

    def put_cached_decision(self, cache_key, proposal):
        raw = json.dumps(proposal, separators=(",", ":"), ensure_ascii=False)
        with self._connect() as c:
            c.execute("INSERT OR IGNORE INTO decision_cache(cache_key,proposal_json) VALUES(?,?)", (cache_key, raw))
