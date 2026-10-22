import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
import logging, traceback
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from storage import Store
from invoice_ai import propose_batch

APP_VERSION = "1.0.1"
BASE_URL = os.getenv("A2A_BASE_URL", "").rstrip("/")
DB_PATH = os.getenv("DB_PATH", "./ga3.sqlite3")
store = Store(DB_PATH)
app = FastAPI(title="GA3 Invoice Action Agent", version=APP_VERSION)
# Process-local lock is helpful for dev, but correctness is also enforced with SQLite transactions.
operation_lock = threading.RLock()

CLAIM_BATCH = "application/vnd.ga5.invoice-claim-batch+json"
PROPOSALS = "application/vnd.ga5.invoice-action-proposals+json"
RESULTS = "application/vnd.ga5.invoice-action-results+json"
RECEIPTS = "application/vnd.ga5.invoice-action-receipts+json"
ACTIONS = {"settle_invoice", "request_approval", "hold_invoice", "reject_duplicate", "open_exception"}
TERMINAL = {"TASK_STATE_COMPLETED", "TASK_STATE_CANCELED", "TASK_STATE_FAILED"}


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def state(task):
    return task.get("status", {}).get("state", "")


def task_response(task):
    return {"task": task}

def a2a_response(content, status_code=200):
    return JSONResponse(
        status_code=status_code,
        content=content,
        media_type="application/a2a+json",
    )


def make_artifact(media_type, data, name):
    return {"artifactId": str(uuid.uuid4()), "name": name,
            "parts": [{"mediaType": media_type, "data": data}]}


def artifact_data(task, media_type):
    for artifact in task.get("artifacts", []):
        for part in artifact.get("parts", []):
            if part.get("mediaType") == media_type and isinstance(part.get("data"), dict):
                return part["data"]
    return None


def message_data(message, media_type):
    for part in message.get("parts", []):
        if part.get("mediaType") == media_type and isinstance(part.get("data"), dict):
            return part["data"]
    raise HTTPException(status_code=400, detail="Invalid message part")


def make_task(task_id, context_id, message, task_state, artifacts=None, metadata=None):
    return {
        "id": task_id,
        "contextId": context_id,
        "status": {"state": task_state, "timestamp": now()},
        "history": [message],
        "artifacts": artifacts or [],
        "kind": "task",
        "metadata": metadata or {},
    }


def auth_principal(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")
    token = authorization[len("Bearer "):]
    if not token.strip():
        raise HTTPException(status_code=401, detail="Unauthorized")
    # The task says each Bearer token is a separate principal, so accept any nonempty token.
    # Hash it so raw secrets are never persisted.
    return hashlib.sha256(token.encode()).hexdigest()


def validate_a2a(a2a_version: str | None, content_type: str | None = None):
    if a2a_version != "1.0":
        raise HTTPException(status_code=400, detail="Unsupported A2A version")
    if content_type is not None and content_type.split(";")[0].strip().lower() != "application/a2a+json":
        raise HTTPException(status_code=415, detail="Unsupported media type")


def conflict(code):
    return JSONResponse(status_code=409, content={"error": {"code": code}})


@app.get("/.well-known/agent-card.json")
def agent_card():
    base = BASE_URL or "https://REPLACE-WITH-YOUR-RENDER-URL/a2a"
    return {
        "name": "GA3 Invoice Action Agent",
        "description": "Evidence-based invoice action proposals with approval-gated receipt handling.",
        "version": APP_VERSION,
        "capabilities": {"streaming": False, "pushNotifications": False, "stateTransitionHistory": True},
        "supportedInterfaces": [{"url": base, "protocolBinding": "HTTP+JSON", "protocolVersion": "1.0"}],
        "defaultInputModes": [CLAIM_BATCH, RESULTS],
        "defaultOutputModes": [PROPOSALS, RECEIPTS],
        "skills": [{
            "id": "invoice_action_agent",
            "name": "Invoice Action Agent",
            "description": "Analyzes invoice packages, proposes evidence-backed actions, and executes only accepted results.",
            "tags": ["invoice", "reconciliation", "approval", "idempotency"],
        }],
    }


@app.post("/a2a/message:send")
async def message_send(
    request: Request,
    authorization: str | None = Header(default=None),
    a2a_version: str | None = Header(default=None, alias="A2A-Version"),
):
    principal = auth_principal(authorization)
    validate_a2a(a2a_version, request.headers.get("content-type"))
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")
    message = body.get("message")
    if not isinstance(message, dict) or message.get("role") != "ROLE_USER" or not isinstance(message.get("messageId"), str):
        raise HTTPException(status_code=400, detail="Invalid message envelope")
    message_id = message["messageId"]
    digest = canonical_hash(message)  # configuration is intentionally excluded
    previous = store.get_message(principal, message_id)
    if previous:
        if previous["message_hash"] != digest:
            return conflict("IDEMPOTENCY_CONFLICT")
        return a2a_response(task_response(previous["task"]))

    with operation_lock:
        previous = store.get_message(principal, message_id)
        if previous:
            if previous["message_hash"] != digest:
                return conflict("IDEMPOTENCY_CONFLICT")
            return a2a_response(task_response(previous["task"]))

        has_batch = any(p.get("mediaType") == CLAIM_BATCH for p in message.get("parts", []))
        has_results = any(p.get("mediaType") == RESULTS for p in message.get("parts", []))
        if has_batch == has_results:
            raise HTTPException(status_code=400, detail="Unsupported or ambiguous message part")

        if has_batch:
            batch = message_data(message, CLAIM_BATCH)
            batch_id, packages = batch.get("batchId"), batch.get("packages")
            if not isinstance(batch_id, str) or not isinstance(packages, list) or not packages:
                raise HTTPException(status_code=400, detail="Invalid batch")

            # Reserve the (principal, messageId) in SQLite BEFORE calling the model.
            # This deduplicates across processes, not just within this worker.
            reservation_owner = str(uuid.uuid4())
            wait_deadline = time.monotonic() + 120.0
            while True:
                reservation = store.reserve_initial(
                    principal, message_id, digest, reservation_owner, lease_seconds=180
                )
                if reservation["kind"] == "conflict":
                    return conflict("IDEMPOTENCY_CONFLICT")
                if reservation["kind"] == "replay":
                    return a2a_response(task_response(reservation["task"]))
                if reservation["kind"] == "acquired":
                    break
                if time.monotonic() >= wait_deadline:
                    # Do not start a second model call while another live reservation exists.
                    raise HTTPException(status_code=503, detail="Request is still processing; retry shortly")
                time.sleep(0.1)

            try:
                try:
                    proposals = propose_batch(packages, str(batch.get("policyRevision", "")), DB_PATH)
                except Exception:
                    logging.error("propose_batch failed:\n%s", traceback.format_exc())
                    raise
                if len(proposals) != len(packages):
                    raise HTTPException(status_code=502, detail="Decision count mismatch")
                package_ids = [p.get("packageId") for p in proposals]
                action_ids = [p.get("actionId") for p in proposals]
                if any(not isinstance(x, str) or not x for x in package_ids) or len(set(package_ids)) != len(package_ids):
                    raise HTTPException(status_code=502, detail="Invalid proposal package IDs")
                if len(set(action_ids)) != len(action_ids):
                    raise HTTPException(status_code=502, detail="Duplicate action IDs")
                artifact = make_artifact(PROPOSALS, {"batchId": batch_id, "proposals": proposals}, "Invoice action proposals")
                task_id = str(uuid.uuid4())
                context_id = message.get("contextId") or str(uuid.uuid4())
                task = make_task(task_id, context_id, message, "TASK_STATE_INPUT_REQUIRED", [artifact],
                                 {"principal": principal, "batchId": batch_id, "proposalMessageId": message_id})
                committed = store.commit_initial(
                    principal, message_id, digest, task, reservation_owner
                )
                if committed["kind"] == "conflict":
                    return conflict("IDEMPOTENCY_CONFLICT")
                if committed["kind"] == "replay":
                    return a2a_response(task_response(committed["task"]))
                return a2a_response(task_response(task))
            except BaseException:
                store.release_initial(principal, message_id, reservation_owner)
                raise

        # Results continuation
        task_id = message.get("taskId")
        context_id = message.get("contextId")
        if not isinstance(task_id, str) or not isinstance(context_id, str):
            raise HTTPException(status_code=400, detail="Missing task/context")
        result_data = message_data(message, RESULTS)
        # Receipt/cancel race and terminal replay are serialized transactionally by Store.
        result_hash = digest
        outcome = store.complete_from_results(
            principal=principal,
            task_id=task_id,
            context_id=context_id,
            message=message,
            message_id=message_id,
            message_hash=result_hash,
            result_data=result_data,
        )
        if outcome["kind"] == "conflict":
            return conflict(outcome["code"])
        if outcome["kind"] == "not_found":
            raise HTTPException(status_code=404, detail="Task not found")
        if outcome["kind"] == "invalid":
            raise HTTPException(status_code=409, detail="Task/result mismatch")
        return a2a_response(task_response(outcome["task"]))


@app.get("/a2a/tasks")
def list_tasks(authorization: str | None = Header(default=None),
               a2a_version: str | None = Header(default=None, alias="A2A-Version")):
    principal = auth_principal(authorization)
    validate_a2a(a2a_version)
    return a2a_response({"tasks": store.list_tasks(principal)})


@app.get("/a2a/tasks/{task_id}")
def read_task(task_id: str, authorization: str | None = Header(default=None),
              a2a_version: str | None = Header(default=None, alias="A2A-Version")):
    principal = auth_principal(authorization)
    validate_a2a(a2a_version)
    task = store.get_task(principal, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return a2a_response(task)


@app.post("/a2a/tasks/{task_id}:cancel")
def cancel_task(task_id: str, authorization: str | None = Header(default=None),
                a2a_version: str | None = Header(default=None, alias="A2A-Version")):
    principal = auth_principal(authorization)
    validate_a2a(a2a_version)
    outcome = store.cancel(principal, task_id)
    if outcome["kind"] == "not_found":
        raise HTTPException(status_code=404, detail="Task not found")
    if outcome["kind"] == "conflict":
        return conflict("TASK_TERMINAL")
    return a2a_response(outcome["task"])


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/debug/last")
def debug_last(key: str = ""):
    expected = os.getenv("DEBUG_KEY", "")
    if not expected or key != expected:
        raise HTTPException(status_code=404, detail="Not found")
    base = os.path.dirname(os.path.abspath(DB_PATH))
    out = {}
    for name in ("last_invalid.json", "last_batch.json"):
        try:
            with open(os.path.join(base, name), encoding="utf-8") as f:
                out[name] = json.load(f)
        except Exception:
            out[name] = None
    return out

@app.get("/debug/all")
def debug_all(key: str = ""):
    expected = os.getenv("DEBUG_KEY", "")
    if not expected or key != expected:
        raise HTTPException(status_code=404, detail="Not found")
    path = os.path.join(os.path.dirname(os.path.abspath(DB_PATH)), "debug_batches.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []
