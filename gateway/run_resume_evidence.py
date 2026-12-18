"""The unknown-outcome record a restart-resume note carries for the interrupted turn's unanswered tool calls.

Before the model sees the history, sequence repair (``session_rules.turns._prune_unanswered_tool_calls``)
drops a tool call with no recorded result, name and id included. The resume note tells the model to
inspect such a call before retrying it, so the note itself names each one; without it the model cannot
tell "never attempted" from "possibly done" (an order submitted, a message sent).

``resume_evidence_history`` supplies the rows that still hold those calls: the stored transcript read
before alternation repair. ``unanswered_tool_calls_record`` names the interrupted turn's calls in them that
the replay history does not show with a result (up to 8, then a count), or says it cannot list them when
that read failed.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any, Sequence

from gateway.session_transcript import TranscriptReadError
from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS, coalesce_tool_call_id, message_uid_or_none, repair_message_sequence, tool_call_id_variants,
    tool_result_id_variants, uid_list,
)

logger = logging.getLogger(__name__)

# Enough of each call's arguments to identify the action; the note is not a transcript.
_ARGS_CHARS = 300
_MAX_CALLS = 8
_UNREAD_RECORD = ("\n\nWhether the interrupted turn made tool calls could not be read back; any action requested "
                  "after the last user message may have run. Inspect state before repeating it.")


def _last_user_uid(history: Sequence[dict]) -> str | None:
    for row in reversed(history):
        if row.get('role') == 'user':
            uid = message_uid_or_none(row)
            # A repaired snapshot merges user;user into one row; the raw read's last user is its last absorbed uid.
            absorbed = uid_list(row.get(ABSORBED_MESSAGE_UIDS))
            return absorbed[-1] if uid and absorbed else uid
    return None


def _without_chatter(history):
    return [m for m in history if not (m.get('role') == 'user' and m.get('observed') and m.get('content'))]


class _UnreadTranscript(list):
    """The loaded history standing in for a transcript that could not be read: its repair already dropped
    the unanswered calls, so the note must say it cannot list them instead of reading as every call answered."""


def resume_evidence_history(store, entry, ctx, agent_history, *, separate_observed: bool):
    """The stored transcript before alternation repair, for the resume note. Falls back to ``agent_history``
    when the rows cannot be matched to the loaded snapshot's turn (no message uid, other session, other last
    user or addressed message), and marks the fallback when the read itself fails."""
    snapshot = ctx.history or ()
    uid = _last_user_uid(snapshot)
    if not uid or not ctx.session_id or getattr(entry, 'session_id', None) != ctx.session_id:
        return agent_history
    try:
        raw = store.load_transcript(ctx.session_id, repair_alternation=False)
    except TranscriptReadError:
        logger.warning("Resume note for session %s cannot list the interrupted turn's tool calls (transcript read "
                       "failed); the note tells the model to inspect state before repeating any action", ctx.session_id)
        return _UnreadTranscript(agent_history)
    if _last_user_uid(raw) != uid:
        return agent_history
    if separate_observed:
        addressed = _last_user_uid(_without_chatter(snapshot))
        raw = _without_chatter(raw)
        if not addressed or _last_user_uid(raw) != addressed:
            return agent_history
    return [m for m in raw if m.get('role') not in {'system', 'session_meta'}]


def _call_line(tc: Any) -> str:
    fn = tc.get("function") if isinstance(tc, dict) else None
    fn = fn if isinstance(fn, dict) else {}
    args = fn.get("arguments")
    args = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
    if len(args) > _ARGS_CHARS:
        args = args[:_ARGS_CHARS] + "…"
    return f"- {fn.get('name') or '(unnamed tool)'} {args} (call id {coalesce_tool_call_id(tc) or 'unknown'})"


def _last_turn(history: Sequence[dict]) -> list[dict]:
    start = max((i + 1 for i, m in enumerate(history) if isinstance(m, dict) and m.get("role") == "user"), default=0)
    return [m for m in history[start:] if isinstance(m, dict)]


def _shown_calls(history: Sequence[dict]) -> list[frozenset[str]]:
    # One id-variant set per call the replay shows answered, in order: the call survives its sequence repair
    # with a result in the tool run right after it (Codex interims survive without one).
    turn = copy.deepcopy(_last_turn(history))
    repair_message_sequence(None, turn)
    shown: list[frozenset[str]] = []
    for i, msg in enumerate(turn):
        if msg.get("role") != "assistant":
            continue
        results: set[str] = set()
        for follower in turn[i + 1:]:
            if follower.get("role") != "tool":
                break
            results |= tool_result_id_variants(follower.get("tool_call_id"))
        shown += [ids for tc in msg.get("tool_calls") or () if (ids := tool_call_id_variants(tc)) & results]
    return shown


def unanswered_tool_calls_record(history: Sequence[dict], shown: Sequence[dict] | None = None) -> str:
    """Name each tool call of the interrupted turn (after the last user row of ``history``) that the model
    will not see with a result, as a note suffix; ``""`` when it sees every one. ``shown`` is the replay
    history (default ``history``). A call counts as seen when one call of ``shown`` with a matching id
    survives sequence repair with its result; each such call accounts for one call of ``history``, in
    order, so an id reused in a later round of the turn is still named. An unread transcript gives the
    could-not-read sentence instead."""
    if isinstance(history, _UnreadTranscript):
        return _UNREAD_RECORD
    unclaimed = _shown_calls(history if shown is None else shown)
    lines: list[str] = []
    for msg in _last_turn(history):
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            ids = tool_call_id_variants(tc)
            claim = next((n for n, shown_ids in enumerate(unclaimed) if shown_ids & ids), None)
            if claim is None:
                lines.append(_call_line(tc))
            else:
                del unclaimed[claim]
    if not lines:
        return ""
    more = f"\n- … and {len(lines) - _MAX_CALLS} more" if len(lines) > _MAX_CALLS else ""
    return ("\n\nThese tool calls of the interrupted turn have no result in the history (outcome UNKNOWN; they "
            "may have run):\n" + "\n".join(lines[:_MAX_CALLS]) + more)
