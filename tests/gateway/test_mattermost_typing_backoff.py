"""Typing outages must not flood requests/logs or gate real message delivery."""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
from aiohttp import web
import pytest
import pytest_asyncio

from gateway.config import PlatformConfig
from plugins.platforms.mattermost import adapter as mm


@pytest_asyncio.fixture
async def typing_server(monkeypatch):
    state = SimpleNamespace(status=503, calls=0, now=100.0)

    async def typing(request):
        state.calls += 1
        await request.json()
        return web.json_response({"status": "OK"}, status=state.status)

    async def post(request):
        return web.json_response({"id": "real-message"})

    app = web.Application()
    app.router.add_post("/api/v4/users/bot/typing", typing)
    app.router.add_post("/api/v4/posts", post)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        adapter = mm.MattermostAdapter(PlatformConfig(
            enabled=True, token="test-token", extra={"url": f"http://127.0.0.1:{runner.addresses[0][1]}"}))
        adapter._bot_user_id = "bot"
        monkeypatch.setattr(mm, "monotonic", lambda: state.now, raising=False)
        async with aiohttp.ClientSession() as session:
            adapter._session = session
            yield adapter, state
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_outage_coalesces_requests_and_logs_then_recovers(typing_server, caplog):
    adapter, state = typing_server
    caplog.set_level(logging.INFO, logger=mm.__name__)
    await adapter.send_typing("channel-a")
    # A server outage affects every channel/thread on this adapter.
    await asyncio.gather(*(adapter.send_typing(f"channel-{i}") for i in range(20)))
    assert state.calls == 1
    state.now += 59
    await adapter.send_typing("channel-b")
    assert state.calls == 1
    state.now += 1
    await adapter.send_typing("channel-b")
    assert state.calls == 2
    warnings = [r for r in caplog.records if r.name == mm.__name__ and r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "503" in warnings[0].getMessage()

    # Even during the cooldown, normal posts work immediately.
    result = await adapter.send("channel-a", "A real message")
    assert result.success and result.message_id == "real-message"
    state.status = 200
    state.now += 60
    await adapter.send_typing("channel-a")
    await adapter.send_typing("channel-b")
    assert state.calls == 4  # No throttling of healthy typing across threads.
    assert any("recovered" in r.getMessage() and "2" in r.getMessage() for r in caplog.records)

    # A new outage emits a new warning, not a permanently silenced failure.
    state.status = 502
    await adapter.send_typing("channel-a")
    assert len([r for r in caplog.records if r.name == mm.__name__ and r.levelno >= logging.WARNING]) == 2


@pytest.mark.asyncio
async def test_concurrent_failed_probes_are_serialized(typing_server):
    adapter, state = typing_server
    await asyncio.gather(*(adapter.send_typing("channel") for _ in range(20)))
    assert state.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [aiohttp.ClientConnectionError("offline"), TimeoutError("slow")])
async def test_transport_failures_enter_cooldown(typing_server, caplog, error):
    adapter, state = typing_server
    adapter._session = SimpleNamespace(post=lambda *a, **kw: (_ for _ in ()).throw(error))
    caplog.set_level(logging.WARNING, logger=mm.__name__)
    await adapter.send_typing("channel")
    adapter._api_post = AsyncMock(return_value={"status": "OK"})
    await adapter.send_typing("channel")
    adapter._api_post.assert_not_awaited()
    assert len([r for r in caplog.records if r.name == mm.__name__ and r.levelno >= logging.WARNING]) == 1
    state.now += 60
    await adapter.send_typing("channel")
    adapter._api_post.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_probe_propagates_and_still_throttles(typing_server):
    adapter, state = typing_server
    started = asyncio.Event()

    async def pending(*args):
        started.set()
        await asyncio.Future()

    adapter._api_post = AsyncMock(side_effect=pending)
    task = asyncio.create_task(adapter.send_typing("channel"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    adapter._api_post = AsyncMock(return_value={"status": "OK"})
    await adapter.send_typing("channel")
    adapter._api_post.assert_not_awaited()
    state.now += 60
    await adapter.send_typing("channel")
    adapter._api_post.assert_awaited_once()


@pytest.mark.asyncio
async def test_real_post_errors_remain_visible_during_typing_outage(typing_server, caplog):
    adapter, _ = typing_server
    caplog.set_level(logging.WARNING, logger=mm.__name__)
    await adapter.send_typing("channel")
    # No route exists here; this must still log its normal API error.
    assert await adapter._api_post("missing-post-route", {}) == {}
    assert any(r.levelno == logging.ERROR and "missing-post-route" in r.getMessage() for r in caplog.records)
