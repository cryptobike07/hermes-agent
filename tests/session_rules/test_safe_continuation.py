"""Eligibility for finishing a lost turn with an answer-only step: only a serial turn whose every call has
a finished tool result and no assistant row after the last one, with every safety fence read and clear,
is eligible."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.message_sanitization import close_interrupted_tool_sequence
from agent.replay_cleanup import strip_dangling_tool_call_tail
from agent.stream_delivery import withhold_held_row
from agent.tool_dispatch_helpers import make_tool_result_message
from session_rules.safe_continuation import ContinuationReason, evaluate_safe_continuation

_HINT_SUFFIX = "\n\n[Subdirectory context discovered: sub/AGENTS.md]\nUse tabs."

FENCES_CLEAR = dict(has_unverified_hold=False, user_stopped=False, pending_wait=False, followup_started=False)


def _user(text: str = "append once", **extra) -> dict:
    return {"role": "user", "content": text, **extra}


def _asst_call(*ids: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": tc_id, "type": "function", "function": {"name": "terminal", "arguments": "{}"}} for tc_id in ids
        ],
    }


def _tool_result(tc_id: str, text: str = "ok", name: str = "terminal", **kwargs) -> dict:
    return make_tool_result_message(name, text, tc_id, **kwargs)


def _evaluate(rows, **fences):
    return evaluate_safe_continuation(rows, **{**FENCES_CLEAR, **fences})


def test_serial_turn_ending_on_a_finished_tool_result_is_eligible():
    single = [_user(), _asst_call("c1"), _tool_result("c1", "APPENDED:M1")]
    verdict = _evaluate(single)
    assert verdict.eligible is True
    assert verdict.reason is ContinuationReason.ELIGIBLE
    assert verdict.completed_tool_call_ids == ("c1",)

    serial = [
        _user("two steps"),
        _asst_call("c1"),
        _tool_result("c1", "step1"),
        _user("background job finished", display_kind="process_complete"),
        _asst_call("c2"),
        _tool_result("c2", "step2", effect_disposition="none"),
    ]
    verdict = _evaluate(serial)
    assert verdict.eligible is True
    assert verdict.completed_tool_call_ids == ("c1", "c2")

    trailing_bookkeeping = [*single, _user("background job finished", display_kind="process_complete")]
    assert _evaluate(trailing_bookkeeping).eligible is True


@pytest.mark.parametrize(
    ("fence", "reason"),
    [
        ("has_unverified_hold", ContinuationReason.UNVERIFIED_WORKER_HOLD),
        ("user_stopped", ContinuationReason.USER_STOPPED),
        ("pending_wait", ContinuationReason.PENDING_WAIT),
        ("followup_started", ContinuationReason.FOLLOWUP_ALREADY_STARTED),
    ],
)
def test_a_set_or_unreadable_fence_refuses(fence, reason):
    rows = [_user(), _asst_call("c1"), _tool_result("c1")]
    assert _evaluate(rows, **{fence: True}).reason is reason
    unreadable = _evaluate(rows, **{fence: None})
    assert unreadable.eligible is False
    assert unreadable.reason is ContinuationReason.FENCE_UNREADABLE


def test_fences_have_no_permissive_default():
    with pytest.raises(TypeError):
        evaluate_safe_continuation([_user(), _asst_call("c1"), _tool_result("c1")])  # ty: ignore[missing-argument]


@pytest.mark.parametrize("banner", [None, "Partial answer before the stop."])
def test_a_stored_stop_mark_refuses(banner):
    rows = [_user(), _asst_call("c1"), _tool_result("c1")]
    assert close_interrupted_tool_sequence(rows, banner, stopped=True)
    verdict = _evaluate(rows)
    assert verdict.eligible is False
    assert verdict.reason is ContinuationReason.USER_STOPPED


def test_a_hidden_post_tool_row_means_the_follow_up_started():
    placeholder = [_user(), _asst_call("c1"), _tool_result("c1")]
    assert close_interrupted_tool_sequence(placeholder, None)
    assert placeholder[-1]["display_kind"] == "hidden"
    assert _evaluate(placeholder).reason is ContinuationReason.FOLLOWUP_ALREADY_STARTED

    agent = SimpleNamespace(_hold_stream=True, show_commentary=True, _strip_think_blocks=lambda text: text)
    held = withhold_held_row(agent, {"role": "assistant", "content": "Appended M1 once."})
    assert held["display_kind"] == "hidden"
    rows = [_user(), _asst_call("c1"), _tool_result("c1"), held]
    assert _evaluate(rows).reason is ContinuationReason.FOLLOWUP_ALREADY_STARTED


def test_a_user_steer_after_the_tool_result_refuses():
    rows = [_user(), _asst_call("c1"), _tool_result("c1"), _user("stop, do something else", display_kind="steer")]
    assert _evaluate(rows).reason is ContinuationReason.UNEXPECTED_USER_ROW


@pytest.mark.parametrize(
    "result",
    [
        _tool_result("c1", "Error executing tool 'terminal': timed out after 30.0s", effect_disposition="unknown"),
        _tool_result("c1", json.dumps({"error": "Tool execution cancelled. Turn interrupted", "status": "cancelled"})),
        _tool_result("c1", "[Tool execution cancelled — terminal was abandoned: interrupt requested]"),
        _tool_result("c1", json.dumps({"output": "partial\n[Command interrupted]", "exit_code": 130})),
        _tool_result("c1", "[Tool execution cancelled — mcp_files_write was skipped. Turn interrupted]",
                     name="mcp_files_write"),
        _tool_result("c1", json.dumps({"output": "partial\n[Command interrupted]", "exit_code": 130}) + _HINT_SUFFIX),
        _tool_result("c1", "partial\n[execution interrupted]" + _HINT_SUFFIX),
        _tool_result("c1", json.dumps({"output": "partial\n[Command timed out after 30s]", "exit_code": 124})),
        _tool_result("c1", json.dumps({"output": "", "exit_code": 124, "error": "Command timed out after 30 seconds"})),
        _tool_result("c1", json.dumps({"error": "Tool execution cancelled. Turn interrupted", "status": "cancelled"},
                                      indent=2)),
        _tool_result("c1", "partial\n[Command interrupted]", name="mcp_files_write"),
    ],
    ids=["unknown-effect", "cancelled-envelope", "abandoned", "interrupted-output", "wrapped-cancel",
         "interrupted-with-suffix", "interrupted-text-with-suffix", "timed-out-output", "timed-out-error",
         "multiline-cancelled-envelope", "wrapped-interrupted"],
)
def test_a_result_that_does_not_prove_the_call_finished_refuses(result):
    verdict = _evaluate([_user(), _asst_call("c1"), result])
    assert verdict.eligible is False
    assert verdict.reason is ContinuationReason.UNVERIFIED_TOOL_RESULT
    assert verdict.completed_tool_call_ids == ()


def test_an_orphan_recovery_result_refuses():
    recovered = strip_dangling_tool_call_tail([_user(), _asst_call("c1")])
    assert recovered[-1]["role"] == "tool"
    assert _evaluate(recovered).reason is ContinuationReason.UNVERIFIED_TOOL_RESULT


def test_uncertain_transcript_shapes_refuse():
    assert _evaluate([]).reason is ContinuationReason.MISSING_TURN_ANCHOR
    assert _evaluate([_user("hi")]).reason is ContinuationReason.NO_VERIFIED_TOOL_RESULT
    assert _evaluate([_user(), _asst_call("c1")]).reason is ContinuationReason.UNANSWERED_TOOL_CALL
    assert _evaluate([_user(), _asst_call("c1"), "not a row"]).reason is ContinuationReason.MALFORMED_ROW

    parallel = [_user("run two"), _asst_call("c1", "c2"), _tool_result("c1"), _tool_result("c2")]
    assert _evaluate(parallel).reason is ContinuationReason.PARALLEL_TOOL_ROUND

    answered = [_user(), _asst_call("c1"), _tool_result("c1"), {"role": "assistant", "content": "Done!"}]
    assert _evaluate(answered).reason is ContinuationReason.ALREADY_ANSWERED

    mismatched = [_user(), _asst_call("c1"), _tool_result("wrong_id")]
    assert _evaluate(mismatched).reason is ContinuationReason.UNMATCHED_TOOL_RESULT

    two_users = [_user("a"), _asst_call("c1"), _tool_result("c1"), _user("b")]
    assert _evaluate(two_users).reason is ContinuationReason.UNEXPECTED_USER_ROW

    call_while_unanswered = [_user(), _asst_call("c1"), _asst_call("c2"), _tool_result("c2")]
    assert _evaluate(call_while_unanswered).reason is ContinuationReason.UNANSWERED_TOOL_CALL

    no_call_id = [_user(), _asst_call(""), _tool_result("")]
    assert _evaluate(no_call_id).reason is ContinuationReason.UNIDENTIFIED_TOOL_CALL
    repeated_call_id = [_user(), _asst_call("c1"), _tool_result("c1"), _asst_call("c1"), _tool_result("c1")]
    assert _evaluate(repeated_call_id).reason is ContinuationReason.UNIDENTIFIED_TOOL_CALL

    system_row = [_user(), _asst_call("c1"), _tool_result("c1"), {"role": "system", "content": "note"}]
    assert _evaluate(system_row).reason is ContinuationReason.UNEXPECTED_MESSAGE_ROLE


def test_a_finished_result_with_appended_hints_stays_eligible():
    finished = json.dumps({"output": "built", "exit_code": 0}) + _HINT_SUFFIX
    assert _evaluate([_user(), _asst_call("c1"), _tool_result("c1", finished)]).eligible is True
