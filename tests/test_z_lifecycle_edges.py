"""Local-only GA3 lifecycle/idempotency regression tests; never calls the grader or AI API."""
import copy
import uuid

import pytest
from fastapi.testclient import TestClient

import main
from storage import Store

A2A_JSON = "application/a2a+json"
CLAIM_BATCH = "application/vnd.ga5.invoice-claim-batch+json"
PROPOSALS = "application/vnd.ga5.invoice-action-proposals+json"
RESULTS = "application/vnd.ga5.invoice-action-results+json"
RECEIPTS = "application/vnd.ga5.invoice-action-receipts+json"
HEADERS = {"Authorization": "Bearer lifecycle-user", "A2A-Version": "1.0", "Content-Type": A2A_JSON}


@pytest.fixture
def env(tmp_path, monkeypatch):
    db_path = str(tmp_path / "lifecycle.sqlite3")
    monkeypatch.setattr(main, "DB_PATH", db_path)
    monkeypatch.setattr(main, "store", Store(db_path))
    client = TestClient(main.app)
    calls = {"count": 0}

    def fake_propose_batch(packages, policy_revision, db_path_arg):
        calls["count"] += 1
        return [
            {
                "packageId": p["packageId"],
                "actionId": "action-id-" + p["packageId"],
                "action": "hold_invoice",
                "facts": {"vendorName": "Acme Ltd", "invoiceNumber": p["packageId"], "amountMinor": 12500, "currency": "INR"},
                "evidenceRefs": ["invoice.pdf#p1", "po.pdf#p2", "email.eml#p3"],
                "rationale": "Hold invoice based on invoice.pdf#p1 and po.pdf#p2 because the evidence requires review.",
            }
            for p in packages
        ]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)
    return client, calls


def send(client, message, headers=None, configuration=None):
    body = {"message": message}
    if configuration is not None:
        body["configuration"] = configuration
    return client.post("/a2a/message:send", headers=headers or HEADERS, json=body)


def initial_message(message_id="initial-1", package_ids=("pkg-1", "pkg-2")):
    return {
        "role": "ROLE_USER",
        "messageId": message_id,
        "contextId": "context-1",
        "parts": [{"mediaType": CLAIM_BATCH, "data": {
            "batchId": "batch-1", "policyRevision": "rev-1",
            "packages": [{"packageId": p, "documents": []} for p in package_ids],
        }}],
    }


def result_message(task, message_id="continue-1", outcomes=None):
    artifact = next(a for a in task["artifacts"] for p in a["parts"] if p["mediaType"] == PROPOSALS)
    proposals = artifact["parts"][0]["data"]["proposals"]
    outcomes = outcomes or {}
    results = []
    for p in proposals:
        results.append({
            "packageId": p["packageId"], "actionId": p["actionId"], "action": p["action"],
            "outcome": outcomes.get(p["packageId"], "ACCEPTED"),
            "receiptNonce": "nonce-" + p["packageId"],
        })
    return {
        "role": "ROLE_USER", "messageId": message_id,
        "taskId": task["id"], "contextId": task["contextId"],
        "parts": [{"mediaType": RESULTS, "data": {"batchId": "batch-1", "results": results}}],
    }


def receipt_executions(task):
    found = []
    for artifact in task.get("artifacts", []):
        for part in artifact.get("parts", []):
            if part.get("mediaType") == RECEIPTS:
                found.extend(part["data"].get("executions", []))
    return found


def test_initial_retry_returns_same_task_without_reproposing(env):
    client, calls = env
    message = initial_message()
    first = send(client, message)
    replay = send(client, message)
    assert first.status_code == replay.status_code == 200
    assert first.json()["task"]["id"] == replay.json()["task"]["id"]
    assert calls["count"] == 1


def test_changed_content_with_same_message_id_is_409(env):
    client, _ = env
    assert send(client, initial_message()).status_code == 200
    changed = initial_message(package_ids=("pkg-1", "pkg-DIFFERENT"))
    response = send(client, changed)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


def test_key_order_and_configuration_do_not_change_idempotency(env):
    client, calls = env
    message = initial_message()
    first = send(client, message, configuration={"temperature": 0})
    # Rebuild the message with recursively reordered dictionary keys.
    reordered = {
        "parts": [{"data": message["parts"][0]["data"], "mediaType": CLAIM_BATCH}],
        "contextId": message["contextId"], "messageId": message["messageId"], "role": message["role"],
    }
    second = send(client, reordered, configuration={"temperature": 1, "extra": "ignored"})
    assert first.status_code == second.status_code == 200
    assert first.json()["task"]["id"] == second.json()["task"]["id"]
    assert calls["count"] == 1


def test_only_accepted_results_create_execution_receipts(env):
    client, _ = env
    task = send(client, initial_message()).json()["task"]
    continuation = result_message(task, outcomes={"pkg-2": "REJECTED"})
    response = send(client, continuation)
    assert response.status_code == 200
    updated = response.json()["task"]
    assert updated["status"]["state"] == "TASK_STATE_COMPLETED"
    executions = receipt_executions(updated)
    assert [e["packageId"] for e in executions] == ["pkg-1"]


def test_cancelled_task_cannot_later_be_completed(env):
    client, _ = env
    task = send(client, initial_message()).json()["task"]
    cancel = client.post(f"/a2a/tasks/{task['id']}:cancel", headers=HEADERS)
    assert cancel.status_code == 200
    assert cancel.json()["status"]["state"] == "TASK_STATE_CANCELED"
    response = send(client, result_message(task))
    assert response.status_code == 409
    reread = client.get(f"/a2a/tasks/{task['id']}", headers=HEADERS)
    assert reread.json()["status"]["state"] == "TASK_STATE_CANCELED"


def test_other_principal_cannot_read_task(env):
    client, _ = env
    task = send(client, initial_message()).json()["task"]
    outsider = {"Authorization": "Bearer completely-different-user", "A2A-Version": "1.0"}
    response = client.get(f"/a2a/tasks/{task['id']}", headers=outsider)
    assert response.status_code in (403, 404)
    assert client.get("/a2a/tasks", headers=outsider).json() == {"tasks": []}


def test_repeated_continuation_message_does_not_duplicate_receipts(env):
    client, _ = env
    task = send(client, initial_message()).json()["task"]
    continuation = result_message(task, message_id="continuation-stable")
    first = send(client, continuation)
    replay = send(client, copy.deepcopy(continuation))
    assert first.status_code == replay.status_code == 200
    first_task, replay_task = first.json()["task"], replay.json()["task"]
    assert first_task["id"] == replay_task["id"]
    assert first_task["status"]["state"] == replay_task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert len(receipt_executions(first_task)) == len(receipt_executions(replay_task)) == 2
    assert sum(1 for a in replay_task["artifacts"] for p in a["parts"] if p["mediaType"] == RECEIPTS) == 1
