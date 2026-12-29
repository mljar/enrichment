"""Lazy, local Studio transport. Provider configuration stays on the server."""

from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock, Timer
from typing import Optional

import httpx

from ..exceptions import (
    EnrichmentError,
    ProviderConfigurationError,
    ProviderResponseError,
    ProviderTemporaryError,
)
from ..models import CompletionRequest, CompletionResult
from .base import Provider


_UNAVAILABLE = "Cannot reach Studio. Restart this notebook in Studio and try again."
_ERRORS = {
    "changed": "The AI destination changed. Check Studio settings and run enrichment again.",
    "access": "Check your Studio account and the selected AI provider in Settings.",
    "offline": "Airplane Mode is on. Choose a local AI provider in Studio.",
    "model": "Select the desired model in Studio Settings before running enrichment.",
    "limit": "Enrichment reached the provider's limit. Check your usage and try later.",
    "invalid": "The AI provider returned an incomplete enrichment result.",
    "expired": "This enrichment operation expired. Run enrichment again.",
    "failed": "Studio could not process this input. Check your AI provider settings.",
}


class _RetryBuffer:
    """Keep one interrupted operation's completed values in this kernel only."""

    def __init__(self):
        self.lock = Lock()
        self.pending = self.expiry = None

    def take(self, key):
        with self.lock:
            pending, self.pending = self.pending, None
            if self.expiry:
                self.expiry.cancel()
                self.expiry = None
            return pending[1] if pending and pending[0] == key else {}

    def remember(self, key, values):
        if not values or len(values) > 10000 or sum(map(len, values.values())) > 2_000_000:
            return
        entry = (key, values)

        def expire():
            with self.lock:
                if self.pending is entry:
                    self.pending = self.expiry = None

        with self.lock:
            if self.expiry:
                self.expiry.cancel()
            self.pending = entry
            self.expiry = Timer(300, expire)
            self.expiry.daemon = True
            self.expiry.start()


class StudioAdapter:
    """One local connection pool per kernel, never a cached provider selection."""

    def __init__(self, path: str):
        try:
            config = json.loads(Path(path).read_text(encoding="utf-8"))
            port, base, secret = config["port"], config["base"], config["secret"]
            if (type(port) is not int or not 1 <= port <= 65535
                    or not isinstance(base, str) or not base.startswith("/")
                    or not isinstance(secret, str) or not secret.isascii() or not secret):
                raise ValueError
        except (OSError, ValueError, TypeError, KeyError):
            raise ProviderConfigurationError(_UNAVAILABLE) from None
        self._url = f"http://127.0.0.1:{port}{base.rstrip('/')}/api/ai/enrichment"
        self.recovery = _RetryBuffer()
        self._client = httpx.Client(
            trust_env=False, follow_redirects=False,
            headers={"Authorization": f"Bearer {secret}"},
        )

    def post(self, action: str, **fields) -> dict:
        try:
            response = self._client.post(
                self._url,
                json={"action": action, **fields},
                timeout=310 if action == "row" else 10,
            )
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError
        except (httpx.HTTPError, ValueError, TypeError):
            raise ProviderConfigurationError(_UNAVAILABLE) from None
        if response.status_code == 200 and data.get("ok") is True:
            return data
        # Only the server can classify a request as safe to retry. Never echo
        # an upstream error body, an internal model identifier or credentials.
        code = data.get("error")
        if code == "temporary":
            error = ProviderTemporaryError("Studio's AI provider is temporarily busy.")
            delay = data.get("retry_after")
            if delay is not None:
                if type(delay) not in (int, float) or not 0 <= delay <= 60:
                    raise ProviderConfigurationError(_ERRORS["limit"])
                error.retry_after = delay
            raise error
        if code in ("invalid", "failed"):
            raise ProviderResponseError(_ERRORS[code])
        raise ProviderConfigurationError(_ERRORS.get(str(code), _UNAVAILABLE))

    def for_operation(self, model: Optional[str]) -> Provider:
        info = self.post("open", model=model)
        if (not isinstance(info.get("provider"), str) or not info["provider"]
                or not isinstance(info.get("operation"), str) or not info["operation"]):
            raise ProviderConfigurationError(_UNAVAILABLE)
        return StudioProvider(self, info)


@lru_cache(maxsize=1)
def adapter(path: str) -> StudioAdapter:
    return StudioAdapter(path)


class StudioProvider(Provider):
    """Interactive rows use the same pinned Studio selection for this call."""

    operation_scoped = True

    def __init__(self, transport: StudioAdapter, info: dict):
        self._transport = transport
        self._operation = info["operation"]
        self._stop_reason = None
        self._closed = False
        self.name = info["provider"]
        self.default_model = None if self.name == "mljar" else info.get("model")
        self._selection = info.get("selection")
        if self._selection:
            self.recovery = transport.recovery

    def recovery_key(self, prompt, output_col, items):
        digest = hashlib.sha256(json.dumps([prompt, output_col]).encode())
        for item in items:
            digest.update(json.dumps([item.input_data, item.positions], default=str).encode())
        return self._selection, self.name, self.default_model, digest.digest()

    def complete(self, request: CompletionRequest) -> CompletionResult:
        if request.model is not None and request.model != self.default_model:
            raise ProviderConfigurationError(_ERRORS["model"])
        if request.response_schema is not None:
            raise ProviderConfigurationError("Studio enrichment expects a text result.")
        if self._stop_reason:
            raise ProviderConfigurationError(self._stop_reason)
        try:
            data = self._transport.post(
                "row", operation=self._operation, instructions=request.instructions,
                input_data=json.loads(json.dumps(request.input_data, default=str)),
            )
        except ProviderConfigurationError as exc:
            # Stop even with on_error="keep". Only already in-flight calls
            # can reach the server after a destination or access change.
            self._stop_reason = str(exc)
            raise
        content = data.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError(_ERRORS["invalid"])
        return CompletionResult(
            content=content, model=self.default_model,
            input_tokens=data.get("input_tokens"), output_tokens=data.get("output_tokens"),
        )

    def progress(self, report):
        try:
            from IPython import get_ipython
            from IPython.display import display
        except ImportError:
            return None
        if not getattr(get_ipython(), "kernel", None):
            return None
        return _StudioProgress(report, display)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_reason = self._stop_reason or _ERRORS["expired"]
        try:
            self._transport.post("close", operation=self._operation)
        except EnrichmentError:
            # The server also expires abandoned operations after kernel shutdown.
            pass

class _StudioProgress:
    """One replaceable display. Plain text also works in non-Studio viewers."""

    def __init__(self, report, display):
        self.report = report
        self._display = display
        self._handle = None
        self._last = 0.0
        self._started = time.monotonic()

    def update(self, n=0, *, final=False):
        now = time.monotonic()
        if not final and now - self._last < 0.25:
            return
        self._last = now
        report = self.report
        total = report.total_rows
        done = report.completed + report.failed + report.skipped
        percent = round(100 * done / total) if total else 100
        label = {"mljar": "MLJAR AI", "ollama": "Ollama", "openrouter": "OpenRouter"}.get(report.provider, "Studio")
        text = f"Enriching with {label} · {done}/{total} rows · {percent}%"
        if report.skipped:
            text += f" · {report.skipped} skipped"
        if report.failed:
            text += f" · {report.failed} failed"
        if report.retries:
            text += f" · {report.retries} retries"
        if final and done < total:
            text += " · stopped"
        if not final and report.skipped < done < total:
            seconds = round((now - self._started) * (total - done) / (done - report.skipped))
            text += f" · ~{seconds}s left"
        data = {
            "application/vnd.mljar.enrichment+json": {"done": done, "total": total},
            "text/plain": text,
            "text/html": (
                f'<div style="padding:6px 0;font:inherit">{text}<br>'
                f'<progress aria-label="Enrichment" value="{done}" max="{max(1,total)}" '
                'style="width:100%;height:10px;accent-color:#7954ce"></progress></div>'
            ),
        }
        if self._handle is None:
            self._handle = self._display(data, raw=True, display_id=True)
        else:
            self._handle.update(data, raw=True)

    def close(self):
        self.update(final=True)
