"""SQLite reservation arbitration across separate OS processes.

Run from the project root with: python -m pytest -q tests/test_cross_process_reservation.py
This tests the DB-backed reservation primitive; it does not call the model or grader.
"""
import multiprocessing
import uuid

from storage import Store


def _reserve_worker(db_path, barrier, queue, owner_token):
    # Import/use Store inside each spawned process so each worker opens its own SQLite connection.
    store = Store(db_path)
    barrier.wait(timeout=15)
    result = store.reserve_initial(
        principal="cross-process-test-user",
        message_id="cross-process-test-message",
        message_hash="same-semantic-message-hash",
        owner_token=owner_token,
        lease_seconds=180,
    )
    queue.put(result["kind"])


def test_two_processes_cannot_both_reserve_same_initial_message(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    db_path = str(tmp_path / "cross_process.sqlite3")
    # Initialize schema before starting workers.
    Store(db_path)
    barrier = ctx.Barrier(2)
    queue = ctx.Queue()
    owners = [str(uuid.uuid4()), str(uuid.uuid4())]
    processes = [
        ctx.Process(target=_reserve_worker, args=(db_path, barrier, queue, owner))
        for owner in owners
    ]

    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=25)

    try:
        assert all(not process.is_alive() for process in processes), "worker process hung"
        assert [process.exitcode for process in processes] == [0, 0]
        results = [queue.get(timeout=5) for _ in processes]
        assert results.count("acquired") == 1, results
        assert results.count("wait") == 1, results
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        queue.close()
        queue.join_thread()
