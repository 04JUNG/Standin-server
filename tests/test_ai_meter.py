import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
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


def test_flash_lite_pose_generation_uses_minimal_thinking_and_one_receipt(receipts, monkeypatch):
    from src.config import CFG, GEMINI_FLASH_LITE
    from src.natural_pose import generation_settings
    from src.natural_pose_worker import GeminiSpecPlanner
    from src.vlm import openai_transport

    calls = []
    def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text='{"base":"stand"}', usage_metadata=SimpleNamespace(
            prompt_token_count=1000, cached_content_token_count=500, total_token_count=1500))

    def client(provider, **kwargs):
        assert provider == "gemini"
        return nullcontext(SimpleNamespace(models=SimpleNamespace(generate_content=generate)))

    monkeypatch.setattr(openai_transport, "content_client", client)
    monkeypatch.setattr(CFG, "vlm_provider", "gemini")
    monkeypatch.setattr(CFG, "gemini_model", GEMINI_FLASH_LITE)
    monkeypatch.delenv("POSE_GENERATION_PROVIDER", raising=False)
    monkeypatch.delenv("POSE_GENERATION_MODEL", raising=False)
    monkeypatch.setenv("STANDIN_AI_SCOPE", '{"installation":"B","operation":"semantic"}')
    assert generation_settings() == ("gemini", GEMINI_FLASH_LITE)
    planner = GeminiSpecPlanner({"vocabulary": {}}, generation_settings()[1])
    assert planner("팔을 내린다", None, [], 3) == {"base": "stand"}
    call, = calls
    assert call["model"] == GEMINI_FLASH_LITE
    assert call["config"].thinking_config.thinking_level.value.lower() == "minimal"
    assert call["config"].thinking_config.thinking_budget is None
    reserve, finish = receipts
    assert reserve["model"] == GEMINI_FLASH_LITE and finish["id"] == reserve["id"]
    assert finish["usage"] == dict(input=1000, cached=500, output=500)
    monkeypatch.setenv("POSE_GENERATION_MODEL", "gemini-2.5-flash")
    assert generation_settings() == ("gemini", "gemini-2.5-flash")


def test_flash_lite_profile_replaces_all_serving_models():
    from src.config import GEMINI_FLASH_LITE

    path = Path(__file__).resolve().parents[1] / "config" / "serving-gemini-flash-lite.json"
    profile = json.loads(path.read_text(encoding="utf8"))
    for key in ("VLM_PROVIDER", "BODY_VLM_PROVIDER", "POSE_GENERATION_PROVIDER"):
        assert profile[key] == "gemini"
    for key in ("GEMINI_MODEL", "BODY_VLM_MODEL", "POSE_GENERATION_MODEL",
                "BODY_COARSE_FAMILY_REVIEW_MODEL", "SKELETON_REPAIR_MODEL"):
        assert profile[key] == GEMINI_FLASH_LITE
    assert profile["VLM_BODY_THINKING_LEVEL"] == "minimal"
    assert profile["ROUTING_LUNA_SIX_FIELD_ENABLED"] == "0"
    assert not any("KEY" in k or "SECRET" in k for k in profile)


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
