import asyncio
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from src import ai_meter as meter
from src.vlm.openai_transport import OpenAIContentClient


@pytest.fixture
def receipts(monkeypatch):
    events = []
    monkeypatch.setenv("AI_METER_URL", "http://meter.invalid/calls")
    monkeypatch.setenv("AI_METER_SECRET", "test" * 8)
    monkeypatch.delenv("STANDIN_AI_SCOPE", raising=False)
    monkeypatch.setattr(meter, "_send", events.append)
    return events


def test_meter_missing_or_denied_device_never_starts_provider(receipts, monkeypatch):
    def deny(_event):
        raise meter.MeterError("denied")

    with pytest.raises(meter.MeterError):
        meter.metered("gpt-6-luna", lambda: pytest.fail("provider called"))
    monkeypatch.setenv("STANDIN_AI_SCOPE", '{"installation":"B"}')
    monkeypatch.setattr(meter, "_send", deny)
    with pytest.raises(meter.MeterError):
        meter.metered("gpt-6-luna", lambda: pytest.fail("provider called"))


def test_sdk_failure_after_usage_is_still_accounted_once(receipts):
    usage = dict(input_tokens=1000, input_tokens_details=dict(cached_tokens=500), output_tokens=20)
    client = OpenAIContentClient(client=SimpleNamespace(responses=SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(status="incomplete", usage=usage))))
    request = SimpleNamespace(url=SimpleNamespace(path="/analyze"), headers={
        "X-Standin-Installation": "A", "X-Standin-Code-Id": "code-A"})

    async def invoke(_):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(copy_context().run, meter.generate, client,
                                 model="gpt-6-luna", contents="private prompt")
            with pytest.raises(ValueError, match="incomplete"):
                future.result()
        assert "code-A" in meter.child_env()["STANDIN_AI_SCOPE"]

    asyncio.run(meter.metering_context(request, invoke))
    assert not meter.scope()
    reserve, finish = receipts
    assert reserve["installation"] == "A" and reserve["operation"] == "analysis"
    assert finish["id"] == reserve["id"]
    assert finish["usage"] == dict(input=1000, cached=500, output=20)
    assert "private prompt" not in str(receipts)


def test_provider_failure_releases_hold_and_gemini_counts_include_thinking(receipts, monkeypatch):
    monkeypatch.setenv("STANDIN_AI_SCOPE", '{"installation":"B"}')
    with pytest.raises(TimeoutError):
        meter.metered("gpt-6-luna", lambda: (_ for _ in ()).throw(TimeoutError()))
    assert receipts[1]["usage"] is None
    assert meter.counts(dict(usageMetadata=dict(promptTokenCount=300, totalTokenCount=530,
                                               candidatesTokenCount=30, cachedContentTokenCount=120))) == {
        "input": 300, "output": 230, "cached": 120}


def test_outbox_retries_lost_receipt_before_next_provider_call(receipts, monkeypatch, tmp_path):
    monkeypatch.setenv("AI_METER_OUTBOX", str(tmp_path))
    monkeypatch.setenv("STANDIN_AI_SCOPE", '{"installation":"A"}')
    def outage(event):
        receipts.append(event)
        if event["action"] == "finish":
            raise meter.MeterError("offline")
    monkeypatch.setattr(meter, "_send", outage)
    response = {"usage": {"input_tokens": 40, "output_tokens": 20}}
    assert meter.metered("gpt-6-luna", lambda: response) == response
    assert len(list(tmp_path.glob("*.json"))) == 1
    monkeypatch.setattr(meter, "_send", receipts.append)
    meter.metered("gpt-6-luna", lambda: response)
    assert receipts[1] == receipts[2]
    assert not list(tmp_path.iterdir())
