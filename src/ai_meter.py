"""Account for each provider call, including retries and invalid model output.

The trusted BFF sets the installation and code after authenticating the device.
Only numeric usage is sent back over the private container network.
"""
from __future__ import annotations

from contextvars import ContextVar
import json
import logging
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

_scope = ContextVar("ai_scope", default=None)
_log = logging.getLogger(__name__)


async def metering_context(request, call_next):
    path = request.url.path
    operation = ("analysis" if path == "/analyze" else
                 "semantic" if path == "/semantic-search" else
                 "refine" if path.startswith("/refine") else "scene")
    scope = dict(installation=request.headers.get("X-Standin-Installation"),
                 code=request.headers.get("X-Standin-Code-Id"), operation=operation)
    token = _scope.set(scope)
    try:
        return await call_next(request)
    finally:
        _scope.reset(token)


def scope():
    return _scope.get() or json.loads(os.getenv("STANDIN_AI_SCOPE", "{}"))


def child_env():
    return {"STANDIN_AI_SCOPE": json.dumps(scope())}


def worker_headers():
    current = scope()
    return {k: v for k, v in (("X-Standin-Installation", current.get("installation")),
                              ("X-Standin-Code-Id", current.get("code"))) if v}


class MeterError(RuntimeError):
    pass


def _send(event):
    secret = os.environ.get("AI_METER_SECRET", "")
    endpoint = os.environ.get("AI_METER_URL", "")
    if len(secret) < 32 or not endpoint:
        raise MeterError("missing meter configuration")
    req = urllib.request.Request(endpoint, data=json.dumps(event).encode(), headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + secret})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=3) as response:
                if response.status == 204:
                    return
                raise MeterError("invalid meter response")
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                raise MeterError("provider call not authorized") from None
        except OSError:
            pass
        time.sleep(0.1 * (attempt + 1))
    raise MeterError("meter unavailable")


def _field(obj, *names):
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


def counts(response):
    usage = _field(response, "usage", "usage_metadata", "usageMetadata")
    prompt = _field(usage, "input_tokens", "prompt_token_count", "promptTokenCount")
    output = _field(usage, "output_tokens")
    cached = _field(_field(usage, "input_tokens_details"), "cached_tokens")
    if output is None and prompt is not None:
        total = _field(usage, "total_token_count", "totalTokenCount")
        output = (total - prompt if total is not None else
                  (_field(usage, "candidates_token_count", "candidatesTokenCount") or 0)
                  + (_field(usage, "thoughts_token_count", "thoughtsTokenCount") or 0))
        cached = _field(usage, "cached_content_token_count", "cachedContentTokenCount")
    if prompt is None or output is None:
        return None
    return dict(input=prompt, cached=cached or 0, output=output)


def _receipt_dir():
    path = os.getenv("AI_METER_OUTBOX")
    if not path:
        return None
    directory = Path(path)
    directory.mkdir(mode=0o700, exist_ok=True)
    return directory


def _deliver(event, directory):
    # Only UUID and counts. A worker killed during delivery can be retried from
    # the persistent volume. The BFF treats duplicate receipts as a no-op.
    if directory is None:
        _send(event)
        return
    target = directory / (event["id"] + ".json")
    tmp = target.with_suffix(".tmp")
    with tmp.open("x", encoding="utf8") as stream:
        json.dump(event, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(target)
    _send(event)
    target.unlink(missing_ok=True)


def _retry_pending(directory):
    if directory is None:
        return
    for path in directory.glob("*.json"):
        try:
            event = json.loads(path.read_text(encoding="utf8"))
        except FileNotFoundError:
            continue
        if event.get("action") != "finish" or event.get("id") != path.stem:
            raise MeterError("invalid pending meter receipt")
        _send(event)
        path.unlink(missing_ok=True)


def metered(model, invoke, *args, **kwargs):
    if not os.getenv("AI_METER_URL") and not os.getenv("AI_METER_SECRET"):
        return invoke(*args, **kwargs)
    current = scope()
    if not current.get("installation"):
        raise MeterError("missing authenticated device")
    directory = _receipt_dir()
    _retry_pending(directory)
    key = str(uuid.uuid4())
    _send(dict(action="reserve", id=key, model=model, **current))
    usage = None
    try:
        response = invoke(*args, **kwargs)
        usage = counts(response)
        if usage is None:
            _log.warning("AI usage absent for call %s", key)
        return response
    finally:
        try:
            _deliver(dict(action="finish", id=key, usage=usage), directory)
        except MeterError:
            # Never re-run an expensive call just because the receipt failed.
            _log.error("AI settlement failed for call %s", key)
            if directory is None and usage is not None:
                raise


def provider_json(model, request, timeout):
    def read():
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    return metered(model, read)


def generate(client, *, model, **kwargs):
    # OpenAI accounts at responses.create before validation. Gemini at generate_content.
    if getattr(client, "meters_responses", False) is True:
        return client.models.generate_content(model=model, **kwargs)
    return metered(model, lambda: client.models.generate_content(model=model, **kwargs))
