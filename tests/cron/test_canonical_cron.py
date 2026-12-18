"""Agent cron must enter the owner before importing any agent-side storage."""
import asyncio
from contextlib import asynccontextmanager

from cron import scheduler
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def test_agent_cron_is_transport_only_and_refuses_without_owner(monkeypatch):
    from hermes_cli import gateway_client
    calls = []

    @asynccontextmanager
    async def unavailable():
        calls.append('connect')
        raise gateway_client.GatewayClientError('owner_unavailable')
        yield

    monkeypatch.setattr(gateway_client, 'connect_gateway', unavailable)
    monkeypatch.setattr(scheduler, '_prepare_job_prompt', lambda *a: (_ for _ in ()).throw(
        AssertionError('agent prompt preparation belongs to the owner')))
    result = scheduler.run_job({'id': 'job', 'prompt': 'test'}, execution_id='fire')
    assert calls == ['connect']
    assert result[0] is False and 'owner_unavailable' in result[3]


def test_owner_ticker_uses_direct_admission_without_loopback(monkeypatch):
    from gateway import session_cron
    from types import SimpleNamespace
    from hermes_constants import get_hermes_home
    import threading

    async def probe():
        authority = SimpleNamespace(db=SimpleNamespace(db_path=str(get_hermes_home() / 'state.db')),
                                    persistence=storage_handle(get_hermes_home()))
        session_cron.bind_owner(authority)
        calls = []

        async def request(owner, operation, params, actor=None):
            assert owner is authority
            calls.append((operation, threading.get_ident()))
            if operation == 'submit':
                return {'session_id': 'cron-fire', 'admission_id': 'admit'}
            return {'status': 'terminal', 'result': [True, 'document', 'answer', None]}

        monkeypatch.setattr(session_cron, 'operation', request)
        # A nested job must not inherit its parent's execution authorization.
        token = session_cron._execution.set((authority, 'parent-session', 'parent-job', 'parent-fire'))
        try:
            result = await asyncio.to_thread(scheduler.run_job, {'id': 'job'}, execution_id='fire')
        finally:
            session_cron._execution.reset(token)
        assert result == (True, 'document', 'answer', None)
        assert [op for op, _ in calls] == ['submit', 'status']
        assert all(tid == threading.get_ident() for _, tid in calls)
        session_cron.unbind_owner(authority)

    asyncio.run(probe())


def test_lost_cron_ack_retains_identity_instead_of_reporting_failure(tmp_path, monkeypatch):
    from cron.scheduler_authority import run_canonical_job, CronExecutionUnknown
    from hermes_cli import gateway_client
    from hermes_constants import get_hermes_home
    import json
    import pytest

    class Peer:
        async def rpc(self, method, **params):
            raise gateway_client.GatewayClientError('Gateway disconnected')

    @asynccontextmanager
    async def connected():
        yield Peer()

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    with pytest.raises(CronExecutionUnknown):
        run_canonical_job({'id': 'job'}, execution_id='fire')
    records = list((get_hermes_home() / 'cron' / 'admissions').glob('*.json'))
    assert len(records) == 1
    assert json.loads(records[0].read_text())['params']['request_id'] == 'fire'


def test_update_pause_before_admission_retries_once_ready(monkeypatch):
    from cron import scheduler_authority
    from hermes_cli import gateway_client
    from unittest.mock import AsyncMock
    peer = AsyncMock()
    peer.rpc.side_effect = [{'session_id': 's', 'admission_id': 'a'},
                            {'status': 'terminal', 'result': [True, 'doc', 'answer', None]}]
    sleep = AsyncMock()

    @asynccontextmanager
    async def connected():
        if not sleep.await_count:
            raise gateway_client.GatewayUnavailableError('paused', 'draining', 'update_paused')
        yield peer

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    monkeypatch.setattr(asyncio, 'sleep', sleep)
    result = scheduler_authority.run_canonical_job({'id': 'job'}, execution_id='fire-update')
    assert result == (True, 'doc', 'answer', None)
    assert [call.args[0] for call in peer.rpc.await_args_list] == ['cron.submit', 'cron.status']


def test_admitted_cron_redials_lost_gateway_without_resubmitting(monkeypatch):
    from cron import scheduler_authority
    from hermes_cli import gateway_client
    calls, dials = [], []
    real_sleep = asyncio.sleep

    class Peer:
        async def rpc(self, method, **params):
            calls.append(method)
            if method == 'cron.submit':
                return {'session_id': 's', 'admission_id': 'a'}
            if len(dials) == 1:  # the owner loop stalls: this socket dies mid-poll
                raise gateway_client.GatewayClientError(gateway_client.DISCONNECTED)
            assert params == {'session_id': 's', 'admission_id': 'a'}
            return {'status': 'terminal', 'result': [True, 'doc', 'answer', None]}

    @asynccontextmanager
    async def connected():
        dials.append(1)
        yield Peer()

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    monkeypatch.setattr(asyncio, 'sleep', lambda _s: real_sleep(0))
    result = scheduler_authority.run_canonical_job({'id': 'job'}, execution_id='fire-redial')
    assert result == (True, 'doc', 'answer', None)
    assert calls == ['cron.submit', 'cron.status', 'cron.status'] and len(dials) == 2


def test_long_run_gets_a_fresh_redial_window_per_outage(monkeypatch):
    from cron import scheduler_authority
    from hermes_cli import gateway_client
    from types import SimpleNamespace
    clock, dials = [0.0], []
    real_sleep = asyncio.sleep

    class Peer:
        async def rpc(self, method, **params):
            if method == 'cron.submit':
                return {'session_id': 's', 'admission_id': 'a'}
            if len(dials) == 1 and clock[0] >= 3 * 3600:  # hours in, one socket drop
                raise gateway_client.GatewayClientError(gateway_client.DISCONNECTED)
            clock[0] += 3600  # each answered poll lands an hour later: the run outlives REDIAL_WINDOW
            return {'status': 'terminal' if len(dials) == 2 else 'started',
                    'result': [True, 'doc', 'answer', None]}

    @asynccontextmanager
    async def connected():
        dials.append(1)
        yield Peer()

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    monkeypatch.setattr(scheduler_authority, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(asyncio, 'sleep', lambda _s: real_sleep(0))
    result = scheduler_authority.run_canonical_job({'id': 'job'}, execution_id='fire-long')
    assert result == (True, 'doc', 'answer', None) and len(dials) == 2


def test_admitted_cron_still_pauses_after_redial_window(monkeypatch):
    from cron import scheduler_authority
    from hermes_cli import gateway_client
    import pytest
    real_sleep = asyncio.sleep

    class Peer:
        async def rpc(self, method, **params):
            if method == 'cron.submit':
                return {'session_id': 's', 'admission_id': 'a'}
            raise gateway_client.GatewayClientError(gateway_client.DISCONNECTED)

    @asynccontextmanager
    async def connected():
        yield Peer()

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    monkeypatch.setattr(scheduler_authority, 'REDIAL_WINDOW', 0)
    monkeypatch.setattr(asyncio, 'sleep', lambda _s: real_sleep(0))
    with pytest.raises(scheduler_authority.CronExecutionUnknown):
        scheduler_authority.run_canonical_job({'id': 'job'}, execution_id='fire-window')
