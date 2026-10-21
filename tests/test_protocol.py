import os
import tempfile
from fastapi.testclient import TestClient

tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
tmp.close()
os.environ["DB_PATH"] = tmp.name
os.environ["A2A_BASE_URL"] = "https://example.onrender.com/a2a"

# Import after env setup.
import main
client = TestClient(main.app)

def test_health_and_card():
    assert client.get("/health").json() == {"ok": True}
    card = client.get("/.well-known/agent-card.json").json()
    assert card["supportedInterfaces"][0]["url"] == "https://example.onrender.com/a2a"
    assert card["defaultInputModes"][0] == "application/vnd.ga5.invoice-claim-batch+json"

def test_token_principals_are_separate():
    h1 = {"Authorization": "Bearer user-one", "A2A-Version": "1.0"}
    h2 = {"Authorization": "Bearer user-two", "A2A-Version": "1.0"}
    assert client.get("/a2a/tasks", headers=h1).json() == {"tasks": []}
    assert client.get("/a2a/tasks", headers=h2).json() == {"tasks": []}

def test_version_rejected():
    r = client.get("/a2a/tasks", headers={"Authorization": "Bearer user-one", "A2A-Version": "2.0"})
    assert r.status_code == 400

def test_a2a_success_response_content_type():
    headers = {
        "Authorization": "Bearer media-type-test",
        "A2A-Version": "1.0",
    }
    response = client.get("/a2a/tasks", headers=headers)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/a2a+json")



def test_missing_auth_rejected():
    response = client.get("/a2a/tasks", headers={"A2A-Version": "1.0"})
    assert response.status_code in (401, 403)


def test_wrong_version_rejected_on_message_send():
    response = client.post(
        "/a2a/message:send",
        headers={
            "Authorization": "Bearer version-test",
            "A2A-Version": "2.0",
            "Content-Type": "application/a2a+json",
        },
        json={},
    )
    assert response.status_code == 400



def test_invoice_batch_creates_input_required_task(monkeypatch):
    def fake_propose_batch(packages, policy_revision, db_path):
        return [
            {
                "packageId": packages[0]["packageId"],
                "actionId": "test-action-id-12345",
                "action": "hold_invoice",
                "facts": {
                    "vendorName": "Test Vendor",
                    "invoiceNumber": "INV-001",
                    "amountMinor": 12500,
                    "currency": "INR",
                },
                "evidenceRefs": ["[ref1]", "[ref2]", "[ref3]"],
                "rationale": (
                    "hold_invoice: verification is required before payment. "
                    "Evidence [ref1] and [ref2] support this proposed action."
                ),
            }
        ]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)

    response = client.post(
        "/a2a/message:send",
        headers={
            "Authorization": "Bearer lifecycle-test",
            "A2A-Version": "1.0",
            "Content-Type": "application/a2a+json",
        },
        json={
            "message": {
                "role": "ROLE_USER",
                "messageId": "test-message-0001",
                "contextId": "test-context-0001",
                "parts": [
                    {
                        "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
                        "data": {
                            "batchId": "test-batch-0001",
                            "policyRevision": "test-policy-v1",
                            "packages": [{"packageId": "pkg-001"}],
                        },
                    }
                ],
            }
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/a2a+json")

    task = response.json()["task"]
    assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"

    proposals = [
        artifact
        for artifact in task["artifacts"]
        if any(
            part.get("mediaType")
            == "application/vnd.ga5.invoice-action-proposals+json"
            for part in artifact.get("parts", [])
        )
    ]
    assert len(proposals) == 1
    assert task["history"][0]["messageId"] == "test-message-0001"



def test_results_create_receipts_only_for_accepted_actions(monkeypatch):
    def fake_propose_batch(packages, policy_revision, db_path):
        return [
            {
                "packageId": package["packageId"],
                "actionId": f"action-{package['packageId']}-12345",
                "action": "hold_invoice",
                "facts": {
                    "vendorName": "Test Vendor",
                    "invoiceNumber": f"INV-{package['packageId']}",
                    "amountMinor": 12500,
                    "currency": "INR",
                },
                "evidenceRefs": ["[ref1]", "[ref2]", "[ref3]"],
                "rationale": (
                    "hold_invoice: verification is required before payment. "
                    "Evidence [ref1] and [ref2] support this proposed action."
                ),
            }
            for package in packages
        ]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)

    headers = {
        "Authorization": "Bearer receipt-lifecycle-test",
        "A2A-Version": "1.0",
        "Content-Type": "application/a2a+json",
    }

    initial_message = {
        "role": "ROLE_USER",
        "messageId": "receipt-initial-0001",
        "contextId": "receipt-context-0001",
        "parts": [
            {
                "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
                "data": {
                    "batchId": "receipt-batch-0001",
                    "policyRevision": "policy-v1",
                    "packages": [
                        {"packageId": "pkg-A"},
                        {"packageId": "pkg-B"},
                    ],
                },
            }
        ],
    }

    initial_response = client.post(
        "/a2a/message:send", headers=headers,
        json={"message": initial_message},
    )
    assert initial_response.status_code == 200
    task = initial_response.json()["task"]

    proposals_artifact = next(
        artifact for artifact in task["artifacts"]
        if any(
            part.get("mediaType")
            == "application/vnd.ga5.invoice-action-proposals+json"
            for part in artifact.get("parts", [])
        )
    )
    proposals = proposals_artifact["parts"][0]["data"]["proposals"]

    results = []
    for proposal, outcome in zip(proposals, ["ACCEPTED", "REJECTED"]):
        results.append({
            "packageId": proposal["packageId"],
            "actionId": proposal["actionId"],
            "action": proposal["action"],
            "outcome": outcome,
            "receiptNonce": f"nonce-{proposal['packageId']}-unpredictable",
        })

    continuation = {
        "role": "ROLE_USER",
        "messageId": "receipt-result-0001",
        "taskId": task["id"],
        "contextId": task["contextId"],
        "parts": [
            {
                "mediaType": "application/vnd.ga5.invoice-action-results+json",
                "data": {
                    "batchId": "receipt-batch-0001",
                    "results": results,
                },
            }
        ],
    }

    response = client.post(
        "/a2a/message:send", headers=headers,
        json={"message": continuation},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/a2a+json")

    completed = response.json()["task"]
    assert completed["status"]["state"] == "TASK_STATE_COMPLETED"
    assert len(completed["history"]) == 2

    receipt_artifacts = [
        artifact for artifact in completed["artifacts"]
        if any(
            part.get("mediaType")
            == "application/vnd.ga5.invoice-action-receipts+json"
            for part in artifact.get("parts", [])
        )
    ]
    assert len(receipt_artifacts) == 1

    receipt_data = next(
        part["data"] for part in receipt_artifacts[0]["parts"]
        if part.get("mediaType")
        == "application/vnd.ga5.invoice-action-receipts+json"
    )
    executions = receipt_data["executions"]
    assert len(executions) == 1
    assert executions[0]["packageId"] == "pkg-A"
    assert executions[0]["receiptNonce"] == "nonce-pkg-A-unpredictable"



def test_replaying_initial_message_returns_same_task(monkeypatch):
    calls = {"count": 0}

    def fake_propose_batch(packages, policy_revision, db_path):
        calls["count"] += 1
        return [
            {
                "packageId": packages[0]["packageId"],
                "actionId": "stable-action-id-12345",
                "action": "hold_invoice",
                "facts": {
                    "vendorName": "Test Vendor",
                    "invoiceNumber": "INV-101",
                    "amountMinor": 5000,
                    "currency": "INR",
                },
                "evidenceRefs": ["[ref1]", "[ref2]", "[ref3]"],
                "rationale": (
                    "hold_invoice: verification is required before payment. "
                    "Evidence [ref1] and [ref2] support this action."
                ),
            }
        ]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)

    headers = {
        "Authorization": "Bearer replay-test-user",
        "A2A-Version": "1.0",
        "Content-Type": "application/a2a+json",
    }
    payload = {
        "message": {
            "role": "ROLE_USER",
            "messageId": "replay-message-0001",
            "contextId": "replay-context-0001",
            "parts": [{
                "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
                "data": {
                    "batchId": "replay-batch-0001",
                    "policyRevision": "policy-v1",
                    "packages": [{"packageId": "pkg-replay"}],
                },
            }],
        }
    }

    first = client.post("/a2a/message:send", headers=headers, json=payload)
    second = client.post("/a2a/message:send", headers=headers, json=payload)

    assert first.status_code == second.status_code == 200
    assert first.json()["task"]["id"] == second.json()["task"]["id"]
    assert first.json()["task"]["artifacts"] == second.json()["task"]["artifacts"]
    assert calls["count"] == 1


def test_changed_message_with_same_id_conflicts(monkeypatch):
    def fake_propose_batch(packages, policy_revision, db_path):
        return [{
            "packageId": packages[0]["packageId"],
            "actionId": "conflict-action-id-12345",
            "action": "hold_invoice",
            "facts": {
                "vendorName": "Test Vendor",
                "invoiceNumber": "INV-102",
                "amountMinor": 6000,
                "currency": "INR",
            },
            "evidenceRefs": ["[ref1]", "[ref2]", "[ref3]"],
            "rationale": (
                "hold_invoice: verification is required before payment. "
                "Evidence [ref1] and [ref2] support this action."
            ),
        }]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)
    headers = {
        "Authorization": "Bearer conflict-test-user",
        "A2A-Version": "1.0",
        "Content-Type": "application/a2a+json",
    }

    def payload(batch_id):
        return {
            "message": {
                "role": "ROLE_USER",
                "messageId": "same-message-id-0001",
                "contextId": "conflict-context-0001",
                "parts": [{
                    "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
                    "data": {
                        "batchId": batch_id,
                        "policyRevision": "policy-v1",
                        "packages": [{"packageId": "pkg-conflict"}],
                    },
                }],
            }
        }

    first = client.post(
        "/a2a/message:send", headers=headers, json=payload("batch-original")
    )
    changed = client.post(
        "/a2a/message:send", headers=headers, json=payload("batch-changed")
    )

    assert first.status_code == 200
    assert changed.status_code == 409
    assert changed.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


def test_other_token_cannot_read_task(monkeypatch):
    def fake_propose_batch(packages, policy_revision, db_path):
        return [{
            "packageId": packages[0]["packageId"],
            "actionId": "isolation-action-id-12345",
            "action": "hold_invoice",
            "facts": {
                "vendorName": "Test Vendor",
                "invoiceNumber": "INV-103",
                "amountMinor": 7000,
                "currency": "INR",
            },
            "evidenceRefs": ["[ref1]", "[ref2]", "[ref3]"],
            "rationale": (
                "hold_invoice: verification is required before payment. "
                "Evidence [ref1] and [ref2] support this action."
            ),
        }]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)
    owner_headers = {
        "Authorization": "Bearer owner-token-unique",
        "A2A-Version": "1.0",
        "Content-Type": "application/a2a+json",
    }
    payload = {
        "message": {
            "role": "ROLE_USER",
            "messageId": "isolation-message-0001",
            "contextId": "isolation-context-0001",
            "parts": [{
                "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
                "data": {
                    "batchId": "isolation-batch-0001",
                    "policyRevision": "policy-v1",
                    "packages": [{"packageId": "pkg-isolation"}],
                },
            }],
        }
    }

    created = client.post("/a2a/message:send", headers=owner_headers, json=payload)
    assert created.status_code == 200
    task_id = created.json()["task"]["id"]

    outsider_headers = {
        "Authorization": "Bearer outsider-token-unique",
        "A2A-Version": "1.0",
    }
    response = client.get(f"/a2a/tasks/{task_id}", headers=outsider_headers)
    assert response.status_code == 404



def test_cancel_task_and_reject_later_result(monkeypatch):
    def fake_propose_batch(packages, policy_revision, db_path):
        return [{
            "packageId": packages[0]["packageId"],
            "actionId": "cancel-action-id-12345",
            "action": "hold_invoice",
            "facts": {
                "vendorName": "Test Vendor",
                "invoiceNumber": "INV-CANCEL",
                "amountMinor": 5000,
                "currency": "INR",
            },
            "evidenceRefs": ["[ref1]", "[ref2]", "[ref3]"],
            "rationale": (
                "hold_invoice: verification is required before payment. "
                "Evidence [ref1] and [ref2] support this action."
            ),
        }]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)

    headers = {
        "Authorization": "Bearer cancel-lifecycle-user",
        "A2A-Version": "1.0",
        "Content-Type": "application/a2a+json",
    }

    created = client.post(
        "/a2a/message:send",
        headers=headers,
        json={
            "message": {
                "role": "ROLE_USER",
                "messageId": "cancel-lifecycle-initial",
                "contextId": "cancel-lifecycle-context",
                "parts": [{
                    "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
                    "data": {
                        "batchId": "cancel-lifecycle-batch",
                        "policyRevision": "policy-v1",
                        "packages": [{"packageId": "pkg-cancel"}],
                    },
                }],
            }
        },
    )

    assert created.status_code == 200
    task = created.json()["task"]
    task_id = task["id"]

    cancelled = client.post(
        f"/a2a/tasks/{task_id}:cancel",
        headers=headers,
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"]["state"] == "TASK_STATE_CANCELED"

    # A cancelled task must not be completed by a later result continuation.
    proposal = task["artifacts"][0]["parts"][0]["data"]["proposals"][0]
    result_response = client.post(
        "/a2a/message:send",
        headers=headers,
        json={
            "message": {
                "role": "ROLE_USER",
                "messageId": "cancel-lifecycle-result",
                "taskId": task_id,
                "contextId": task["contextId"],
                "parts": [{
                    "mediaType": "application/vnd.ga5.invoice-action-results+json",
                    "data": {
                        "batchId": "cancel-lifecycle-batch",
                        "results": [{
                            "packageId": proposal["packageId"],
                            "actionId": proposal["actionId"],
                            "action": proposal["action"],
                            "outcome": "ACCEPTED",
                            "receiptNonce": "cancel-test-nonce-12345",
                        }],
                    },
                }],
            }
        },
    )

    assert result_response.status_code == 409

    # Re-cancelling the terminal task must also conflict.
    second_cancel = client.post(
        f"/a2a/tasks/{task_id}:cancel",
        headers=headers,
    )
    assert second_cancel.status_code == 409


def test_task_persists_when_store_is_reopened():
    from storage import Store

    original_store = main.store
    task = original_store.list_tasks(
        __import__("hashlib").sha256(
            b"replay-test-user"
        ).hexdigest()
    )

    # The test's purpose is to verify that a new Store instance
    # can read the same SQLite database.
    reopened_store = Store(main.DB_PATH)

    assert reopened_store.list_tasks(
        __import__("hashlib").sha256(
            b"replay-test-user"
        ).hexdigest()
    ) == task


def test_agent_card_contract_fields():
    card = client.get("/.well-known/agent-card.json").json()

    assert isinstance(card["capabilities"], dict)
    assert card["version"]
    assert card["skills"]

    skill = next(
        (s for s in card["skills"] if s.get("id") == "invoice_action_agent"),
        None,
    )
    assert skill is not None
    assert skill["name"]
    assert skill["description"]
    assert skill["tags"]

    interface = card["supportedInterfaces"][0]
    assert interface["protocolBinding"] == "HTTP+JSON"
    assert interface["protocolVersion"] == "1.0"

    assert "application/vnd.ga5.invoice-action-proposals+json" in card["defaultOutputModes"]
    assert "application/vnd.ga5.invoice-action-receipts+json" in card["defaultOutputModes"]


def test_idempotency_ignores_configuration_and_json_key_order(monkeypatch):
    calls = {"count": 0}

    def fake_propose_batch(packages, policy_revision, db_path):
        calls["count"] += 1
        return [{
            "packageId": packages[0]["packageId"],
            "actionId": "canonical-action-id-12345",
            "action": "hold_invoice",
            "facts": {
                "vendorName": "Test Vendor",
                "invoiceNumber": "INV-CANONICAL",
                "amountMinor": 5000,
                "currency": "INR",
            },
            "evidenceRefs": ["[ref1]", "[ref2]", "[ref3]"],
            "rationale": (
                "hold_invoice: verification is required before payment. "
                "Evidence [ref1] and [ref2] support this action."
            ),
        }]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)

    headers = {
        "Authorization": "Bearer canonical-test-user",
        "A2A-Version": "1.0",
        "Content-Type": "application/a2a+json",
    }

    message = {
        "messageId": "canonical-message-0001",
        "role": "ROLE_USER",
        "contextId": "canonical-context-0001",
        "parts": [{
            "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
            "data": {
                "batchId": "canonical-batch-0001",
                "policyRevision": "policy-v1",
                "packages": [{"packageId": "pkg-canonical"}],
            },
        }],
    }

    first = client.post(
        "/a2a/message:send",
        headers=headers,
        json={
            "message": message,
            "configuration": {"returnImmediately": False},
        },
    )

    # Rebuild dictionaries in a different key order.
    reordered_message = {
        "parts": [{
            "data": {
                "packages": [{"packageId": "pkg-canonical"}],
                "policyRevision": "policy-v1",
                "batchId": "canonical-batch-0001",
            },
            "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
        }],
        "contextId": "canonical-context-0001",
        "role": "ROLE_USER",
        "messageId": "canonical-message-0001",
    }

    second = client.post(
        "/a2a/message:send",
        headers=headers,
        json={
            "configuration": {"returnImmediately": True},
            "message": reordered_message,
        },
    )

    assert first.status_code == second.status_code == 200
    assert first.json()["task"] == second.json()["task"]
    assert calls["count"] == 1


def test_concurrent_equivalent_requests_return_same_task(monkeypatch):
    import concurrent.futures
    import threading
    import time

    calls = {"count": 0}
    calls_lock = threading.Lock()

    def fake_propose_batch(packages, policy_revision, db_path):
        with calls_lock:
            calls["count"] += 1
        time.sleep(0.1)
        return [{
            "packageId": packages[0]["packageId"],
            "actionId": "concurrent-action-id-12345",
            "action": "hold_invoice",
            "facts": {
                "vendorName": "Test Vendor",
                "invoiceNumber": "INV-CONCURRENT",
                "amountMinor": 5000,
                "currency": "INR",
            },
            "evidenceRefs": ["[ref1]", "[ref2]", "[ref3]"],
            "rationale": (
                "hold_invoice: verification is required before payment. "
                "Evidence [ref1] and [ref2] support this action."
            ),
        }]

    monkeypatch.setattr(main, "propose_batch", fake_propose_batch)

    headers = {
        "Authorization": "Bearer concurrent-test-user",
        "A2A-Version": "1.0",
        "Content-Type": "application/a2a+json",
    }
    payload = {
        "message": {
            "role": "ROLE_USER",
            "messageId": "concurrent-message-0001",
            "contextId": "concurrent-context-0001",
            "parts": [{
                "mediaType": "application/vnd.ga5.invoice-claim-batch+json",
                "data": {
                    "batchId": "concurrent-batch-0001",
                    "policyRevision": "policy-v1",
                    "packages": [{"packageId": "pkg-concurrent"}],
                },
            }],
        }
    }

    def send_request():
        return client.post("/a2a/message:send", headers=headers, json=payload)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first_future = pool.submit(send_request)
        second_future = pool.submit(send_request)
        first = first_future.result()
        second = second_future.result()

    assert first.status_code == second.status_code == 200
    assert first.json()["task"]["id"] == second.json()["task"]["id"]
    assert first.json()["task"] == second.json()["task"]
    assert calls["count"] == 1
