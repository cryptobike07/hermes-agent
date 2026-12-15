"""Bounded post-exhaustion auto-recovery ladder (#85426, #107307): fallback first, transient
outages only, visible on every surface, interrupt cancels."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.error_classifier import classify_api_error
from agent.turn_api_error import settle_unrecovered_error
from agent.turn_recovery_autorecover import ladder_wait_seconds
from agent.turn_retry_state import TurnRetryState


class _Err(Exception):
    def __init__(self, status_code, message, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.response = SimpleNamespace(headers=headers or {})
        self.body = None


class _Agent:
    """Real seams: fallback state, the status/wait callbacks the surfaces read, the streamed-text
    gate and the interrupt flag; everything else the terminal path touches is a no-op."""
    log_prefix = ""
    verbose = False
    provider = "custom"
    base_url: str
    platform = "cli"
    _credential_pool = None
    _current_streamed_assistant_text = ""
    _interrupt_requested = False
    sleep_outcome = None  # what the (patched) interruptible wait returns

    def __init__(self, *, fallback_left=False, cycles=5, platform="cli"):
        self.statuses, self.waits, self.activated = [], [], []
        self._fallback_left = fallback_left
        self._auto_recovery_cycles = cycles
        self.platform = platform

    def _has_pending_fallback(self):
        return self._fallback_left

    def _try_activate_fallback(self, **kwargs):
        self.activated.append(True)
        return self._fallback_left

    def _try_recover_primary_transport(self, *a, **k):
        return False

    def _has_content_after_think_block(self, text):
        return bool(text.strip())

    def _emit_diagnostic_status(self, text):
        self.statuses.append(str(text))

    def _emit_diagnostic_wait(self, text):
        self.waits.append(str(text))

    def _summarize_api_error(self, error):
        return str(error)

    def _client_log_context(self):
        return ""

    def clear_interrupt(self, **kwargs):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _settle(agent, err, retry=None):
    retry = retry or TurnRetryState(primary_recovery_attempted=True)
    classified = classify_api_error(err, provider=agent.provider)
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), \
            patch("agent.conversation_loop._arm_fallback_restart", lambda a, m, s, r: s), \
            patch("agent.turn_recovery.interruptible_backoff_sleep", lambda agent, *a, **k: agent.sleep_outcome), \
            patch("agent.turn_api_error.max_retries_exhausted_result", lambda *a, **k: {"failed": True}), \
            patch("agent.turn_api_error.nonretryable_client_error_result", lambda *a, **k: {"failed": True, "nonretryable": True}):
        return settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=retry, status_code=getattr(err, "status_code", None),
            error_msg=str(err).lower(), is_context_length_error=False, is_rate_limited=False,
            _is_zai_coding_overload=False, _provider=agent.provider, _base="http://x", _model="m",
            messages=[], api_messages=[], api_kwargs=None, active_system_prompt=None,
            conversation_history=None, approx_tokens=0, retry_count=3, max_retries=3,
            compression_attempts=0, api_call_count=1,
        ), retry


@pytest.mark.parametrize("status,message", [(503, "Service temporarily unavailable"), (529, "Overloaded")])
def test_transient_exhaustion_without_fallback_enters_ladder_and_retries(status, message):
    """No fallback left + 5xx/overloaded + nothing delivered -> one visible cycle, then retry from 0."""
    agent = _Agent()
    verdict, retry = _settle(agent, _Err(status, message))
    assert (verdict.action, verdict.retry_count, retry.auto_recovery_cycles_used) == ("continue", 0, 1)
    assert agent.statuses == agent.waits and len(agent.statuses) == 1
    line = agent.statuses[0]
    assert "(cycle 1/5)" in line


def test_ladder_is_bounded_and_yields_to_fallback_and_shuns_nonretryable():
    agent = _Agent()
    spent = TurnRetryState(primary_recovery_attempted=True, auto_recovery_cycles_used=5)
    verdict, _ = _settle(agent, _Err(503, "down"), retry=spent)
    assert verdict.action == "return" and verdict.result == {"failed": True}
    assert any("gave up after 5 cycles" in s for s in agent.statuses)

    # Fallback first: a remaining fallback engages and the ladder never runs.
    fb = _Agent(fallback_left=True)
    verdict, retry = _settle(fb, _Err(503, "down"))
    assert (verdict.action, fb.activated, retry.auto_recovery_cycles_used) == ("break", [True], 0)

    # Non-retryable classes never enter (401 here) and delivered text is never replayed.
    auth = _Agent()
    verdict, retry = _settle(auth, _Err(401, "Incorrect API key provided"))
    assert verdict.result.get("nonretryable") and retry.auto_recovery_cycles_used == 0
    streamed = _Agent()
    streamed._current_streamed_assistant_text = "Here is the first half of the answer"
    verdict, retry = _settle(streamed, _Err(503, "down"))
    assert (verdict.action, retry.auto_recovery_cycles_used) == ("return", 0)

    # Disabled by config.
    off = _Agent(cycles=0)
    verdict, retry = _settle(off, _Err(503, "down"))
    assert (verdict.action, retry.auto_recovery_cycles_used, off.statuses) == ("return", 0, [])


def test_ladder_schedule_honours_retry_after_and_platform_stop_hint(monkeypatch):
    from agent import retry_utils
    calls = []

    def _recording_backoff(attempt, *, base_delay, max_delay, jitter_ratio):
        calls.append((attempt, base_delay, max_delay))
        return min(base_delay * 2 ** (attempt - 1), max_delay)
    monkeypatch.setattr(retry_utils, "jittered_backoff", _recording_backoff)

    plain = _Err(503, "down")
    assert [ladder_wait_seconds(c, plain) for c in (1, 2, 3, 4, 5)] == [15, 30, 60, 60, 60]
    assert calls[0] == (1, 15.0, 60.0)
    assert ladder_wait_seconds(1, _Err(529, "Overloaded", {"Retry-After": "4"})) == 4
    # Past the 60 s cap the provider's own cooldown is honoured, up to 120 s.
    assert ladder_wait_seconds(1, _Err(529, "Overloaded", {"Retry-After": "90"})) == 90
    assert ladder_wait_seconds(1, _Err(529, "Overloaded", {"Retry-After": "900"})) == 120

    tg = _Agent(platform="telegram")
    _settle(tg, plain)
    assert "send /stop to cancel" in tg.statuses[0]
    cron = _Agent(platform="cron")
    _settle(cron, plain)
    assert cron.statuses[0].endswith("(cycle 1/5)")


def test_interrupt_during_ladder_wait_returns_interrupted_result():
    agent = _Agent()
    agent.sleep_outcome = {"interrupted": True, "completed": False}
    verdict, retry = _settle(agent, _Err(503, "down"))
    assert verdict.action == "return" and verdict.result["interrupted"] is True
    assert retry.auto_recovery_cycles_used == 1


def _connect_error(port):
    """The real wire shape of a dead network: the SDK's APIConnectionError over httpx.ConnectError."""
    import httpx
    import openai
    request = httpx.Request("POST", f"http://127.0.0.1:{port}/v1/chat/completions")
    err = openai.APIConnectionError(request=request)
    err.__cause__ = httpx.ConnectError("[Errno 111] Connection refused")
    return err


def _closed_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_offline_turn_waits_for_the_network_then_resumes_the_same_call(monkeypatch):
    """Retries AND every ladder cycle are spent (5 min into an outage); the route's first hop refuses
    TCP. The turn must park — no cycle spent — and resume the same call once the hop answers again,
    instead of ending in "Your request was not processed". Stop during a probe stuck in DNS wins at
    once, with no "Waiting for network" notice after it."""
    import socket
    import threading
    import time
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    port = _closed_port()
    listener = []

    class _Polling(_Agent):
        @property
        def sleep_outcome(self):  # each poll of the wait; the network comes back during the 2nd
            if len(listener) == 0 and len(self.waits) and self._polls == 1:
                srv = socket.socket()
                srv.bind(("127.0.0.1", port))
                srv.listen()
                listener.append(srv)
            self._polls += 1
            assert self._polls < 50, "wait never noticed the network came back"

    agent = _Polling()
    agent._polls = 0
    agent.base_url = f"http://127.0.0.1:{port}/v1"
    spent = TurnRetryState(primary_recovery_attempted=True, auto_recovery_cycles_used=5)
    try:
        verdict, retry = _settle(agent, _connect_error(port), retry=spent)
    finally:
        for srv in listener:
            srv.close()
    assert (verdict.action, verdict.retry_count, retry.auto_recovery_cycles_used) == ("continue", 0, 5)
    assert agent._polls == 2 and retry.offline_waited_s >= 0
    waiting = [s for s in agent.statuses if "Waiting for network" in s]
    assert len(waiting) == 1 and f"127.0.0.1:{port}" in waiting[0] and "press Esc to stop" in waiting[0]
    assert any("Network back" in s for s in agent.statuses)

    resolving, dns_down = threading.Event(), threading.Event()  # resolver hangs until released (DNS outage)
    real_getaddrinfo = socket.getaddrinfo

    def _hung_resolver(*a, **k):
        resolving.set()
        dns_down.wait(10)
        return real_getaddrinfo(*a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", _hung_resolver)
    stopped = _Agent()
    stopped.base_url = "https://dns-down.invalid/v1"
    stopped.sleep_outcome = {"interrupted": True}
    threading.Thread(target=lambda: resolving.wait(10) and setattr(stopped, "_interrupt_requested", True),
                     daemon=True).start()
    began = time.monotonic()
    try:
        verdict, _ = _settle(stopped, _connect_error(443), retry=TurnRetryState(
            primary_recovery_attempted=True, auto_recovery_cycles_used=5))
    finally:
        dns_down.set()
    # Stop lands while the probe is stuck in DNS: the turn ends well inside the 10 s resolver hold,
    # and never announces a wait the user already cancelled.
    assert time.monotonic() - began < 5.0 and verdict.result == {"interrupted": True}
    assert not any("Waiting for network" in s for s in stopped.statuses)


def test_provider_side_errors_and_a_reachable_host_keep_the_ladder(monkeypatch):
    """Only "can't reach the first hop" waits: an HTTP status, or a hop that accepts TCP, ends the
    turn exactly as before once the ladder is spent; a 0 cap turns the wait off."""
    import socket
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    spent = lambda: TurnRetryState(primary_recovery_attempted=True, auto_recovery_cycles_used=5)
    dead = _Agent()
    dead.base_url = f"http://127.0.0.1:{_closed_port()}/v1"
    verdict, _ = _settle(dead, _Err(503, "Service temporarily unavailable"), retry=spent())
    assert verdict.result == {"failed": True} and not any("network" in s.lower() for s in dead.statuses)

    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        up = _Agent()
        up.base_url = f"http://127.0.0.1:{srv.getsockname()[1]}/v1"
        verdict, _ = _settle(up, _connect_error(srv.getsockname()[1]), retry=spent())
    assert verdict.result == {"failed": True} and not any("network" in s.lower() for s in up.statuses)

    from agent.turn_recovery_autorecover import offline_wait_seconds
    from hermes_constants import get_hermes_home
    for minutes, seconds in [(2, 120.0), (0, 0.0)]:  # the real config loader, last one stays: wait off
        (get_hermes_home() / "config.yaml").write_text(f"agent:\n  offline_wait_minutes: {minutes}\n")
        assert offline_wait_seconds() == seconds
    off = _Agent()
    off.base_url = f"http://127.0.0.1:{_closed_port()}/v1"
    verdict, _ = _settle(off, _connect_error(1), retry=spent())
    assert verdict.result == {"failed": True}


@pytest.fixture
def _probe_tables(monkeypatch):
    """Fresh process-wide probe/reconnect tables and a scripted first hop: ``connects`` records every
    TCP connect, ``hold`` keeps a connect in flight, ``up`` decides whether it succeeds."""
    import contextlib
    import socket
    import threading
    from agent import turn_recovery_autorecover as ar
    monkeypatch.setattr(ar, "_PROBES", {})
    monkeypatch.setattr(ar, "_RELEASES", {})
    state = SimpleNamespace(connects=[], hold=threading.Event(), up=threading.Event())
    state.hold.set()

    def _connect(hop, timeout=None):
        state.connects.append((hop, state.up.is_set()))
        state.hold.wait(10)
        if not state.up.is_set():
            raise ConnectionRefusedError(111, "refused")
        return contextlib.nullcontext()
    monkeypatch.setattr(socket, "create_connection", _connect)
    yield ar, state
    state.up.set()  # a failed assertion must not leave probe or turn threads parked on these events
    state.hold.set()


def test_simultaneous_polls_share_one_probe_per_hop_and_stop_cancels_only_its_turn(_probe_tables, monkeypatch):
    """Two profiles' turns poll the same hop at once: one connect answers both. A third turn on another
    hop is never answered by it. Stop on one turn returns at once while the other still gets the
    verdict, and the shared table keeps only ``(host, port)`` — no URL, credential or profile data."""
    import threading
    from agent.turn_recovery_autorecover import first_hop
    from tests.waiting import wait_until
    ar, net = _probe_tables
    monkeypatch.setattr(ar, "_PROBE_TIMEOUT_S", 30.0)
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    profile_a, profile_b, other = _Agent(), _Agent(), _Agent()
    profile_a.base_url = "https://alice:sk-a-secret@api.example.test/v1"
    profile_b.base_url = "https://bob:sk-b-secret@api.example.test/v2"
    other.base_url = "https://other.example.test/v1"
    hop, other_hop = first_hop(profile_a), first_hop(other)
    assert hop == first_hop(profile_b) == ("api.example.test", 443)
    assert other_hop == ("other.example.test", 443)

    net.hold.clear()
    verdicts = {}
    runs = [threading.Thread(target=lambda a=a, h=h, k=k: verdicts.__setitem__(k, ar.hop_reachable(a, h)), daemon=True)
            for a, h, k in ((profile_a, hop, "a"), (profile_b, hop, "b"), (other, other_hop, "other"))]
    for run in runs[1:]:
        run.start()
    wait_until(lambda: len(net.connects) == 2, timeout=5)
    worker = ar._PROBES[hop][0]
    joined = threading.Event()
    join = worker.join

    def observe_join(timeout=None):
        if threading.current_thread() is runs[0]:
            joined.set()
        return join(timeout)

    monkeypatch.setattr(worker, "join", observe_join)
    runs[0].start()
    assert joined.wait(5)
    profile_a._interrupt_requested = True  # Stop on profile A while the shared probe is still in flight
    runs[0].join(5)
    assert verdicts == {"a": None} and runs[1].is_alive()
    net.up.set()
    net.hold.set()
    for run in runs[1:]:
        run.join(5)
    assert verdicts == {"a": None, "b": True, "other": True}
    assert len(net.connects) == 2 and {h for h, _ in net.connects} == {hop, other_hop}
    assert set(ar._PROBES) <= {hop, other_hop}
    assert "secret" not in repr(ar._PROBES) and "alice" not in repr(ar._PROBES)
    # A later poll by the same turn gets a check that started after its last one, never its own earlier verdict.
    assert ar.hop_reachable(profile_b, hop, newer_than=__import__("time").monotonic()) is True
    assert len(net.connects) == 3
    net.up.clear()
    assert ar.hop_reachable(profile_b, hop) is False


@pytest.mark.parametrize("overrun", ["poll", "probe", "stagger", "down"])
def test_a_hop_answering_at_the_wait_limit_resumes_and_a_silent_one_gives_up(monkeypatch, overrun):
    """The last poll (``poll``), a check (``probe``) or the reconnect stagger (``stagger``) ends past
    the limit: the hop's check still decides, so a hop that answers resumes the same call, and the
    spent budget sends a later connect failure to the ladder. ``down``: the check at the limit fails
    and the wait gives up without another poll."""
    from agent import turn_recovery_autorecover as ar
    now = 0.0
    probes = []

    def check(*args, **kwargs):
        nonlocal now
        probes.append(now)
        if len(probes) == 1 or overrun == "down":
            return False
        if overrun == "probe":
            now = 2.1
        return True

    def sleep(agent, seconds, retry, **kwargs):
        nonlocal now
        now = 2.1 if overrun in ("poll", "down") or now else 1.0

    monkeypatch.setattr(ar, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(ar, "offline_wait_seconds", lambda: 60.0)
    monkeypatch.setattr(ar, "first_hop", lambda agent: ("example.test", 443))
    monkeypatch.setattr(ar, "hop_reachable", check)
    monkeypatch.setattr(ar, "poll_slice", lambda polls: 1.0)
    monkeypatch.setattr(ar, "reconnect_delay", lambda hop: 0.5)
    monkeypatch.setattr("agent.turn_recovery.interruptible_backoff_sleep", sleep)
    agent, retry, err = _Agent(), TurnRetryState(offline_waited_s=58.0), _connect_error(443)
    verdict = ar.wait_for_network(agent, err, classify_api_error(err, provider="custom"), retry,
                                  messages=[], conversation_history=None, api_call_count=1)
    resumed = overrun != "down"
    assert verdict == ({"action": "continue"} if resumed else None)
    assert probes == ([0.0, 2.1] if overrun in ("poll", "down") else [0.0, 1.0])
    assert retry.offline_waited_s == 60.0
    assert any("Network back" in s for s in agent.statuses) is resumed
    assert any("wait limit reached" in s for s in agent.statuses) is not resumed


def test_overlapping_waits_resume_staggered_inside_budget_and_stop_still_wins(_probe_tables, monkeypatch):
    """Two profiles share the reconnect check. A stagger is skipped if it would spend the
    remaining budget, and Stop during a stagger ends the turn like any other poll."""
    import threading
    from agent.turn_recovery_autorecover import wait_for_network
    from tests.waiting import wait_until
    ar, net = _probe_tables
    monkeypatch.setattr(ar, "time", SimpleNamespace(monotonic=lambda: 11.0 if net.up.is_set() else 10.0))
    monkeypatch.setattr(ar, "_RECONNECT_SPACING_S", 5.0)
    monkeypatch.setattr(ar, "offline_wait_seconds", lambda: 60.0)
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    sleeps = []

    def _sleep(agent, seconds, _retry, **kwargs):
        if not net.up.is_set():
            sleeps.append((agent, "down", seconds))
            net.up.wait(10)
            return None
        sleeps.append((agent, "stagger", seconds))
        return agent.sleep_outcome
    monkeypatch.setattr("agent.turn_recovery.interruptible_backoff_sleep", _sleep)
    err = _connect_error(443)
    classified = classify_api_error(err, provider="custom")

    def _wait(agent, retry, out):
        msgs = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "t1", "content": "ok"}]
        before = [dict(m) for m in msgs]
        out[agent] = (wait_for_network(agent, err, classified, retry, messages=msgs,
                                       conversation_history=None, api_call_count=1), msgs == before)

    agents = [_Agent(), _Agent()]
    for agent, key in zip(agents, ("sk-a", "sk-b")):
        agent.base_url = f"https://u:{key}@api.example.test/v1"
    retries = [TurnRetryState(), TurnRetryState(offline_waited_s=57.0)]  # B has 3 s of budget left
    released = []  # (turn index, stagger slot) in release order
    real_delay = ar.reconnect_delay

    def _delay(hop):
        slot = real_delay(hop)
        released.append((int(threading.current_thread().name), slot))
        return slot
    monkeypatch.setattr(ar, "reconnect_delay", _delay)
    out = {}
    runs = [threading.Thread(target=_wait, args=(a, r, out), name=str(i), daemon=True)
            for i, (a, r) in enumerate(zip(agents, retries))]
    for run in runs:
        run.start()
    wait_until(lambda: sum(1 for _, kind, _ in sleeps if kind == "down") == 2, timeout=5)
    net.up.set()
    for run in runs:
        run.join(10)
    assert set(out) == set(agents)  # both turns finished
    assert all(verdict == {"action": "continue"} and kept for verdict, kept in out.values())
    assert [up for _, up in net.connects].count(True) == 1  # one probe saw the reconnect for both
    released.sort(key=lambda item: item[1])
    assert len(released) == 2 and released[0][1] == 0
    second, slot = released[1]
    assert 4.0 < slot <= 10.0
    staggered = [(agents.index(a), s) for a, kind, s in sleeps if kind == "stagger"]
    # A slot past B's 3 s budget is dropped, not slept to the deadline; A (budget left) sleeps it.
    assert staggered == ([] if second == 1 else [(0, slot)])
    assert all(r.offline_waited_s < 60.0 for r in retries)
    assert all(sum("Waiting for network" in s for s in a.statuses) == 1 for a in agents)

    # Stop during the stagger: the interrupted result, no "Network back", the budget untouched.
    late = _Agent()
    late.base_url = "https://api.example.test/v1"
    late.sleep_outcome = {"interrupted": True}
    monkeypatch.setattr(ar, "_PROBES", {})  # a new outage: the reconnect probe above is not reused
    monkeypatch.setattr(ar, "_RELEASES", {("api.example.test", 443): (10.0, 1)})
    net.up.clear()
    t = threading.Thread(target=_wait, args=(late, TurnRetryState(), out), name="2", daemon=True)
    t.start()
    wait_until(lambda: any(a is late for a, *_ in sleeps), timeout=5)
    net.up.set()
    t.join(10)
    assert out[late] == ({"action": "return", "result": {"interrupted": True}}, True)
    assert not any("Network back" in s for s in late.statuses)


def test_a_later_batch_gets_future_slots_in_the_same_release_window(monkeypatch):
    from agent import turn_recovery_autorecover as ar
    hop = ("api.example.test", 443)
    monkeypatch.setattr(ar, "_RELEASES", {})
    now = 100.0
    monkeypatch.setattr(ar, "time", SimpleNamespace(monotonic=lambda: now))
    assert ar.reconnect_delay(hop) == 0
    now += 6.0
    for i in range(1, 9):
        delay = ar.reconnect_delay(hop)
        assert i * ar._RECONNECT_SPACING_S <= delay <= (i + 1) * ar._RECONNECT_SPACING_S


def test_a_large_reconnect_burst_spreads_over_the_window_and_hops_stay_separate(monkeypatch):
    """Sixty turns released by one hop at once resume spread over the stagger window, not piled at its
    cap; a turn on another hop is first in its own queue."""
    from agent import turn_recovery_autorecover as ar
    monkeypatch.setattr(ar, "_RELEASES", {})
    delays = [ar.reconnect_delay(("api.example.test", 443)) for _ in range(60)]
    assert delays[0] == 0 and max(delays) <= ar._RECONNECT_STAGGER_CAP_S
    assert sum(d >= ar._RECONNECT_STAGGER_CAP_S - ar._RECONNECT_SPACING_S for d in delays) <= 3
    assert ar.reconnect_delay(("other.example.test", 443)) == 0
