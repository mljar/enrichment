"""No Studio import at startup, no provider secrets or fallback in the kernel."""

import json
import os
import subprocess
import sys
from unittest.mock import Mock

import httpx
import pandas as pd
import pytest

from enrichment import (
    EnrichmentError,
    Provider,
    ProviderConfigurationError,
    enrich,
    register_provider,
    unregister_provider,
)
from enrichment.providers.resolver import resolve_provider


@pytest.fixture
def local(tmp_path, monkeypatch):
    from enrichment.providers.studio import adapter

    path = tmp_path / "locator.json"
    path.write_text(json.dumps({"port": 1234, "base": "/lab/", "secret": "local"}))
    monkeypatch.setenv("MLJAR_STUDIO_ENRICHMENT", str(path))
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    calls = []
    destinations = iter(["openrouter", "mljar"])
    clients = []
    real_client = httpx.Client

    def request(req):
        assert str(req.url) == "http://127.0.0.1:1234/lab/api/ai/enrichment"
        assert req.headers["authorization"] == "Bearer local"
        assert b"unused" not in req.content
        payload = json.loads(req.content)
        calls.append(payload)
        if payload["action"] == "open":
            name = next(destinations)
            data = {"provider": name, "operation": name + "-job", "model": "demo"}
        elif payload["action"] == "row":
            assert set(payload["input_data"]) == {"text"}
            data = {"content": "ok", "input_tokens": 1}
        else:
            assert payload["action"] == "close"
            data = {}
        return httpx.Response(200, json={"ok": True, **data})

    def client(**kwargs):
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        clients.append(real_client(transport=httpx.MockTransport(request), **kwargs))
        return clients[-1]

    monkeypatch.setattr(httpx, "Client", client)
    yield calls, clients
    adapter.cache_clear()
    for c in clients:
        c.close()


def run(**kwargs):
    return enrich(
        pd.DataFrame({"text": ["a", "a", "b", None], "private": ["x"] * 4}),
        input_col="text", output_col="label", prompt="Classify.", show_progress=False,
        return_report=True, **kwargs,
    )


def test_studio_module_loaded_only_on_resolution(tmp_path):
    env = dict(os.environ, MLJAR_STUDIO_ENRICHMENT=str(tmp_path / "missing"))
    subprocess.run(
        [sys.executable, "-c", """import sys
from enrichment import enrich
assert 'enrichment.providers.studio' not in sys.modules
"""], check=True, env=env,
    )


def test_fresh_selection_and_one_connection_pool(local):
    calls, clients = local
    assert clients == []
    result, report = run()
    assert result.label[:3].tolist() == ["ok"] * 3 and pd.isna(result.label[3])
    assert report.provider == "openrouter" and report.model == "demo"
    assert report.input_tokens == 2
    _, report = run()
    assert report.provider == "mljar" and report.model is None
    assert len(clients) == 1
    assert [r["action"] for r in calls] == ["open", "row", "row", "close"] * 2
    assert [r["operation"] for r in calls if r["action"] == "row"] == [
        "openrouter-job", "openrouter-job", "mljar-job", "mljar-job",
    ]


def test_explicit_and_registered_providers_still_win(local):
    calls, clients = local
    custom = Mock(spec=Provider)
    register_provider("custom", custom)
    try:
        assert resolve_provider() is custom
        explicit = Mock(spec=Provider)
        assert resolve_provider(provider=explicit) is explicit
    finally:
        unregister_provider("custom")
    assert not clients and not calls


def test_unavailable_studio_never_uses_environment_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("MLJAR_STUDIO_ENRICHMENT", str(tmp_path / "missing"))
    with pytest.raises(ProviderConfigurationError, match="Studio"):
        run()


def test_private_failure_closes_operation_without_replaying(local, monkeypatch):
    calls, clients = local
    from enrichment.providers.studio import adapter

    client = adapter(os.environ["MLJAR_STUDIO_ENRICHMENT"])._client
    post = client.post
    failed = []

    def interrupted(*args, **kwargs):
        if kwargs["json"]["action"] == "row":
            failed.append(True)
            return httpx.Response(502, text="PRIVATE_SYN")
        return post(*args, **kwargs)

    monkeypatch.setattr(client, "post", interrupted)
    with pytest.raises(EnrichmentError, match="Studio") as caught:
        run(max_concurrency=1)
    assert "PRIVATE_SYN" not in str(caught.value)
    assert calls[-1]["action"] == "close"
    assert len(failed) <= 2


def test_explicit_batch_does_not_change_providers(local):
    calls, _ = local
    with pytest.raises(TypeError, match="provider-side batches"):
        run(use_batch=True)
    assert [r["action"] for r in calls] == ["open", "close"]


def test_retry_delay_and_successful_rows_are_preserved(local, monkeypatch):
    from enrichment.providers.studio import adapter

    transport = adapter(os.environ["MLJAR_STUDIO_ENRICHMENT"])
    original = transport._client.post
    attempts = []

    def respond(*args, **kwargs):
        payload = kwargs["json"]
        if payload["action"] == "row":
            value = payload["input_data"]["text"]
            attempts.append(value)
            if len(attempts) == 1:
                return httpx.Response(200, json={"ok": False, "error": "temporary", "retry_after": 0})
            if value == "b":
                return httpx.Response(200, json={"ok": False, "error": "access"})
        return original(*args, **kwargs)

    monkeypatch.setattr(transport._client, "post", respond)
    with pytest.raises(EnrichmentError) as caught:
        run(max_concurrency=1, retry_base_delay=1)
    assert attempts == ["a", "a", "b"]
    assert caught.value.partial_result.label.iloc[:2].tolist() == ["ok", "ok"]
    assert caught.value.partial_result.label.iloc[2:].isna().all()
    assert caught.value.report.retries == 1
    assert caught.value.report.completed == 2


def test_interrupt_closes_remote_queue_before_waiting(local, monkeypatch):
    from enrichment import engine
    from enrichment.providers.studio import StudioProvider

    order = []
    original = engine.ThreadPoolExecutor.shutdown
    close = StudioProvider.close

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    def shutdown(*args, **kwargs):
        order.append("wait")
        return original(*args, **kwargs)

    def closing(self):
        order.append("close")
        return close(self)

    monkeypatch.setattr(engine, "as_completed", stop)
    monkeypatch.setattr(engine.ThreadPoolExecutor, "shutdown", shutdown)
    monkeypatch.setattr(StudioProvider, "close", closing)
    with pytest.raises(KeyboardInterrupt):
        run()
    assert order[:2] == ["close", "wait"]
    assert [r["action"] for r in local[0]].count("close") == 1


def test_progress_replaces_initial_display_with_final_counts():
    from enrichment import EnrichmentReport
    from enrichment.providers.studio import _StudioProgress

    display = Mock()
    report = EnrichmentReport(provider="mljar", total_rows=10)
    progress = _StudioProgress(report, display)
    progress.update()
    report.completed, report.failed, report.retries = 9, 1, 2
    progress.close()
    display.assert_called_once()
    data = display.return_value.update.call_args.args[0]
    assert "MLJAR AI" in data["text/plain"]
    assert "10/10" in data["text/plain"]
    assert "1 failed" in data["text/plain"]
    assert data["application/vnd.mljar.enrichment+json"] == {"done": 10, "total": 10}


@pytest.mark.parametrize("change", ["none", "provider", "model", "credential", "prompt", "data", "order", "output", "expired"])
def test_studio_recovers_completed_rows_only_for_an_identical_retry(local, monkeypatch, change):
    from enrichment.providers.studio import adapter

    transport = adapter(os.environ["MLJAR_STUDIO_ENRICHMENT"])
    rows = []
    opened = {"operation": "abc", "provider": "openai", "selection": "first", "model": "demo"}

    def post(action, **fields):
        if action == "open":
            return opened.copy()
        if action == "row":
            item = fields["input_data"]["text"]
            rows.append(item)
            if item == "b" and rows.count("b") == 1:
                return {"content": ""}
            return {"content": item.upper(), "input_tokens": 1}
        assert action == "close"
        return {}

    monkeypatch.setattr(transport, "post", post)
    kwargs = dict(input_col="text", output_col="result", prompt="Capitalize.", max_concurrency=1,
                  show_progress=False, return_report=True)
    df = pd.DataFrame({"text": ["a", "a", "b"]})
    with pytest.raises(EnrichmentError):
        enrich(df, **kwargs)
    assert rows == ["a", "b"]
    assert transport.recovery.pending
    if change == "provider":
        opened["provider"] = "openrouter"
    elif change == "model":
        opened["model"] = "new-model"
    elif change == "credential":
        opened["selection"] = "second"
    elif change == "prompt":
        kwargs["prompt"] = "Uppercase."
    elif change == "data":
        df.loc[2, "text"] = "c"
    elif change == "order":
        df = df.iloc[::-1]
    elif change == "output":
        kwargs["output_col"] = "label"
    elif change == "expired":
        timer = transport.recovery.expiry
        timer.cancel()
        timer.function()
    result, report = enrich(df, **kwargs)
    assert not transport.recovery.pending
    assert result[kwargs["output_col"]].tolist() == df.text.str.upper().tolist()
    assert report.completed == 3 and not report.failed
    assert report.reused == (2 if change == "none" else 0)
    assert report.input_tokens == (1 if change == "none" else 2)
    assert len(rows) == (3 if change == "none" else 4)
    if change == "none":
        assert rows == ["a", "b", "b"]
        # A normal rerun of a completed task always does fresh work.
        _, again = enrich(df, **kwargs)
        assert not again.reused and rows[-2:] == ["a", "b"]


def test_studio_retry_includes_requests_completed_during_shutdown(local, monkeypatch):
    from collections import Counter
    from threading import Event, Lock

    from enrichment.providers.studio import adapter

    transport = adapter(os.environ["MLJAR_STUDIO_ENRICHMENT"])
    closed = Event()
    lock = Lock()
    sent = Counter()
    operations = []

    def post(action, **fields):
        if action == "open":
            operations.append(action)
            return {"operation": str(len(operations)), "provider": "mljar", "selection": "current"}
        if action == "close":
            closed.set()
            return {}
        value = fields["input_data"]["text"]
        with lock:
            sent[value] += 1
        if fields["operation"] == "1":
            if value == "bad":
                return {"content": ""}
            # Let this completion arrive after the failed operation is closed.
            assert closed.wait(5)
        return {"content": value.upper()}

    monkeypatch.setattr(transport, "post", post)
    df = pd.DataFrame({"text": ["first", "bad", "first", "last"]})
    kwargs = dict(input_col="text", output_col="result", prompt="Capitalize.", max_concurrency=2,
                  show_progress=False, return_report=True)
    with pytest.raises(EnrichmentError):
        enrich(df, **kwargs)
    result, report = enrich(df, **kwargs)
    assert result.result.tolist() == ["FIRST", "BAD", "FIRST", "LAST"]
    assert report.reused >= 2
    assert sent == {"first": 1, "bad": 2, "last": 1}
