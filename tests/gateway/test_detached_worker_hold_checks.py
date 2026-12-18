"""The owner's re-checks of a detached worker it could not verify at boot (``gateway.detached_workers``)."""

import asyncio
import logging
import time
from types import SimpleNamespace

import pytest

from gateway import session_detached_workers as detached
from persistence.workers.executions import DetachedHoldVerdict


def _authority(persistence, holds):
    return SimpleNamespace(retiring=False, runner=SimpleNamespace(_draining=False), epoch=2, persistence=persistence,
                           detached_hold_slots=holds, _detached_hold_checks={}, detached_resume_slots={})


def _hold(*, deadline_in):
    now = time.time()
    return {'execution_id': 'admission-worker:a', 'admission_id': 'a', 'target_session_id': 'held-session',
            'pid': 4242, 'first_detected_at': now, 'check_deadline_at': now + deadline_in}


@pytest.mark.asyncio
async def test_a_hold_check_that_crashes_is_logged(caplog):
    def recheck(**_):
        raise RuntimeError('store went away')

    hold = _hold(deadline_in=30)
    authority = _authority(SimpleNamespace(worker_executions=SimpleNamespace(recheck_detached_hold=recheck)),
                           {hold['execution_id']: hold})
    with caplog.at_level(logging.ERROR, logger=detached.__name__):
        detached.schedule_unverified_checks(authority)
        task = authority._detached_hold_checks[hold['execution_id']]
        with pytest.raises(RuntimeError, match='store went away'):
            await task
        await asyncio.sleep(0)
    assert 'hold check died' in caplog.text and 'store went away' in caplog.text


@pytest.mark.asyncio
async def test_a_worker_found_gone_wakes_the_held_session():
    """Once the re-check proves the worker gone the hold is released: the session's paused drain must
    run again, or the lost turn and everything queued behind it stay paused until the next restart."""
    hold = _hold(deadline_in=30)
    woken = []
    authority = _authority(SimpleNamespace(worker_executions=SimpleNamespace(
        recheck_detached_hold=lambda **_: DetachedHoldVerdict(status='dead'))), {})
    authority.wake_after_worker = woken.append
    await detached._run_unverified_check_loop(authority, hold)
    assert woken == ['held-session']


def test_a_hold_past_its_check_window_names_the_session_and_the_remedy(caplog):
    """A hold carried over from an earlier restart is not re-checked again in this run: the log must
    say which session waits and what releases it, since /discard is refused for it."""
    hold = _hold(deadline_in=-1)
    authority = _authority(None, {hold['execution_id']: hold})
    with caplog.at_level(logging.WARNING, logger=detached.__name__):
        detached.schedule_unverified_checks(authority)
    assert not authority._detached_hold_checks and not authority.detached_hold_slots
    assert 'held-session' in caplog.text and 'pid 4242' in caplog.text and 'restart the gateway' in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize('retire_during', ['recheck_alive', 'recheck_dead', 'admission_read'])
async def test_a_recheck_that_returns_to_a_retiring_owner_starts_nothing(monkeypatch, retire_during):
    """Retirement does not wait for a hold check. A recheck (or its admission read) still off the
    loop when the profile begins retiring must neither resume the worker nor wake the session there:
    the profile's ownership is being released, and what the check wrote stays for the next owner."""
    hold = _hold(deadline_in=30)
    woken, started = [], []

    def recheck(**_):
        if retire_during != 'admission_read':
            authority.retiring = True
        if retire_during == 'recheck_dead':
            return DetachedHoldVerdict(status='dead')
        return DetachedHoldVerdict(status='alive', reservation={'admission_id': 'a', 'generation': 3})

    def admission(**_):
        if retire_during == 'admission_read':
            authority.retiring = True
        return SimpleNamespace(status='started', owner_epoch=2, generation=3)

    authority = _authority(SimpleNamespace(worker_executions=SimpleNamespace(recheck_detached_hold=recheck),
                                           admissions=SimpleNamespace(get=admission)), {})
    authority.wake_after_worker = woken.append
    monkeypatch.setattr('gateway.session_authority.admission_row', lambda _row: {'target_session_id': 'held-session'})
    monkeypatch.setattr(detached, 'start_reserved_resume_slots', started.append)
    await detached._run_unverified_check_loop(authority, hold)
    assert woken == [] and started == [] and authority.detached_resume_slots == {}
