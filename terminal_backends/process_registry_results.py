"""Bounded, profile-local receipts for completed terminal processes.

Receipts are read through process_manage, never replayed as notifications or
adopted as live PIDs. Each producer writes its own file so independent one-shot
parents cannot overwrite each other's results in the running-PID checkpoint.
"""

import json
import logging
import math
import re
import time
from hermes_dir_acl import make_user_dir

from gateway.session_detached import detached_key
from hermes_constants import assert_named_profile_home_live, get_hermes_home
from hermes_cli.config_backend import ConfigBackendUnavailable
from persistence import STORE_FAILURES
from utils import atomic_json_write
from utils.text import strip_ansi
from persistence_assembly import open_persistence_reader, profile_scope
from session_rules.automation import admits_identity, encode_completion_identity, process_completion_identity

logger = logging.getLogger("terminal_backends.process_registry")

RESULT_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_RETAINED_RESULTS = 64
_RESULT_FIELDS = (
    "id", "command", "cwd", "task_id", "owner_task_id", "session_key",
    "parent_session_id", "started_at", "exit_code", "completion_reason",
    "termination_source", "notify_on_complete",
)


def output_tail(session, n: int) -> str:
    """Last *n* chars of a session's output with ANSI sequences stripped. The buffer is masked as it
    fills (``ProcessSession._append_locked``), so this cut cannot split a registered secret."""
    return strip_ansi(session.output_buffer[-n:])


def _completion_routes(db, owner: str, route: str):
    """A job can start on the chat and finish detached after /new, or the reverse after /resume."""
    yield route
    conversation = db.sessions.get(owner)
    if conversation and conversation.session_key:
        chat = conversation.session_key
        detached = detached_key(chat, owner)
        if route == chat:
            yield detached
        elif route == detached:
            yield chat


def completion_handoff(session) -> dict:
    """Admission is evidence of a handoff, not of delivery. A missing row never authorizes replay."""
    started = session.started_at
    known_start = type(started) in (int, float) and started > 0 and math.isfinite(started)
    identity = process_completion_identity(session.id, started) if known_start else None
    result = {"parent_session_id": session.parent_session_id, "producer_identity": identity, "admission": "unknown"}
    if not identity or not isinstance(session.session_key, str) or not session.session_key:
        return result
    encoded = encode_completion_identity(identity)
    try:
        with open_persistence_reader(profile_scope().profile_dir, patience_s=0.1, record_init_error=False) as db:
            lineage = db.lineage.lineage(session.parent_session_id)
            if not lineage:
                return result
            owner = db.bindings.lineage_owner(lineage[0])
            for route in _completion_routes(db, owner, session.session_key):
                principal = "automation:" + route
                row = db.admissions.find(session_id=owner, principal_id=principal, request_id=encoded)
                # A batch's row is keyed by its primary alone; a sibling is found only in the row's identities.
                rows = [row] if row else db.admissions.match(session_id=owner, principal_id=principal)
                if any(admits_identity(item.payload, encoded) for item in rows):
                    result["admission"] = "recorded"
                    break
    except (ConfigBackendUnavailable, OSError, ValueError, TypeError, *STORE_FAILURES):
        logger.debug("Could not inspect completion admission for %s", session.id, exc_info=True)
    return result


def _result_paths():
    """Prune by completion time, not start time (jobs can take days)."""
    directory = get_hermes_home() / "logs" / "process-results"
    cutoff = time.time() - RESULT_RETENTION_SECONDS
    retained = []
    for path in directory.glob("proc_*.json"):
        try:
            modified = path.stat().st_mtime
            if modified < cutoff:
                path.unlink(missing_ok=True)
            else:
                retained.append((modified, path))
        except FileNotFoundError:
            continue  # Another producer pruned it.
    retained.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    for _, path in retained[MAX_RETAINED_RESULTS:]:
        path.unlink(missing_ok=True)
    return [path for _, path in retained[:MAX_RETAINED_RESULTS]]


def save_completed_result(session) -> None:
    """Retain *session*'s completion receipt under this profile's logs. A hosted agent's process
    has none on this host: its command and output are the tenant's, kept in the live registry only."""
    if session.sandbox_key:
        return
    from agent.redact import redact_sensitive_text, redact_terminal_output
    from terminal_backends.process_registry import MAX_OUTPUT_CHARS

    with session._receipt_lock:
        with session._lock:
            record = {key: getattr(session, key) for key in _RESULT_FIELDS}
            record["output"] = session.output_buffer[-MAX_OUTPUT_CHARS:]
        # Live-output opt-out must not persist raw credentials in durable receipts.
        record["output"] = redact_terminal_output(record["output"], record["command"], force=True)
        record["command"] = redact_sensitive_text(record["command"], code_file=True, force=True)
        directory = get_hermes_home() / "logs" / "process-results"
        try:
            assert_named_profile_home_live(directory)
            make_user_dir(directory, mode=0o700, parents=True, exist_ok=True)
            atomic_json_write(directory / f"{session.id}.json", record, mode=0o600)
            _result_paths()
        except OSError:
            # Preserve live delivery on disk failure, but never silently claim durability.
            logger.warning("Could not retain completed process result %s", session.id, exc_info=True)


def _owns_result(owner: str, parent: str | None) -> bool:
    if not parent:
        return False
    if owner == parent:
        return True
    # Pure lineage read on the hot path of every retained-result load; a writable open here
    # was one more writer handle per call inside the gateway (#100896).
    with open_persistence_reader(profile_scope().profile_dir) as persistence:
        return persistence.lineage.tip(parent) == owner


def load_completed_results(prefix: str = "") -> dict:
    """Restore read-only snapshots; no process handles, watchers, or queue events."""
    from terminal_backends.process_registry import ProcessSession

    from gateway.session_context import get_session_env
    from terminal_backends.hosted_scope import hosted_scope

    owner = get_session_env("HERMES_SESSION_ID", "")
    # A hosted agent's processes leave no receipt here and it sees no local one: never read or prune them.
    if not owner or hosted_scope() is not None:
        return {}
    results = {}
    try:
        paths = _result_paths()
    except OSError:
        logger.warning("Could not read retained process results", exc_info=True)
        return results
    withheld, failure = [], None
    for path in paths:
        if not path.stem.startswith(prefix):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if record["id"] != path.stem or not re.fullmatch(r"proc_[\w]+", record["id"]):
                continue
            parent = record.get("parent_session_id")
            # An outage is process-wide: after one failed proof, later ones in this load would fail the same way.
            if failure is not None and parent and parent != owner:
                withheld.append(path.stem)
                continue
            if not _owns_result(owner, parent):
                continue
            session = ProcessSession(
                **{key: record[key] for key in _RESULT_FIELDS}, _retained_result=True,
                # Receipts written before processes carried a sandbox are a local activity's.
                sandbox_key=record.get("sandbox_key", ""), exited=True, output_buffer=record["output"],
            )
            session._completion_event.set()
            results[session.id] = session
        except (ConfigBackendUnavailable, *STORE_FAILURES) as exc:
            failure = exc
            withheld.append(path.stem)
        except (OSError, ValueError, KeyError, TypeError):
            logger.debug("Skipping unreadable process result %s", path.name, exc_info=True)
    if withheld:
        # Withheld, not dropped: without proof of the parent the receipts stay on disk for the next read.
        logger.warning("Could not verify access to %d retained process result(s) (%s): %s. Retry once the config "
                       "backend and session store answer; if state.db is missing or corrupt, run `hermes doctor`.",
                       len(withheld), failure, ", ".join(withheld))
    return results
