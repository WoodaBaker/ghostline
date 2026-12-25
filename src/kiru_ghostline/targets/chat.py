"""Any OpenAI-compatible chat endpoint as a Target.

One adapter covers OpenAI, Groq, OpenRouter, vLLM, Ollama and most gateways,
because they all serve POST {base_url}/chat/completions. Standard library only.

Configured by the two variables those tools already use:

  OPENAI_API_KEY    sent as a bearer token; optional for a local server
  OPENAI_BASE_URL   default https://api.openai.com/v1
"""

import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .base import Budget, Target, estimate_tokens

DEFAULT_BASE_URL = "https://api.openai.com/v1"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3
MAX_WAIT_SECONDS = 30


class TargetError(RuntimeError):
    """The endpoint could not be reached, or did not return a completion."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # urllib repeats the Authorization header at whatever host a redirect names.
    def redirect_request(self, *args, **kwargs):
        return None


class ChatTarget(Target):
    def __init__(self, model, base_url=None, api_key=None, timeout=120):
        base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"OPENAI_BASE_URL is not an http(s) URL: {base_url!r}")
        if not model:
            raise ValueError("no model named: use openai:<model>")
        if base_url == DEFAULT_BASE_URL and not api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Set it, or point OPENAI_BASE_URL "
                "at a local server."
            )
        self.model = model
        self.name = f"openai:{model}"
        self.host = parts.hostname
        self.url = f"{base_url}/chat/completions"
        self.timeout = timeout
        self.tokens = {"prompt": 0, "completion": 0}  # as the endpoint reports them
        self._api_key = api_key
        self._open = urllib.request.build_opener(_NoRedirect).open

    def complete(self, prompt: str, budget: Budget, system: str = "", **kwargs) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        # No temperature: several current models reject anything but the default.
        body = json.dumps({"model": self.model, "messages": messages}).encode()

        upcoming = estimate_tokens(prompt) + estimate_tokens(system)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            budget.check_tokens(upcoming)  # before the call is counted or sent
            budget.spend()  # a retry can be billed too
            try:
                before = sum(self.tokens.values())
                text = self._send(body)
                reported = sum(self.tokens.values()) - before
                if reported:
                    budget.add_tokens(reported)
                else:  # the endpoint sent no usage; a guess still keeps the cap working
                    budget.add_tokens(upcoming + estimate_tokens(text), estimated=True)
                return text
            except _Retry as exc:
                if attempt == MAX_ATTEMPTS:
                    raise TargetError(f"{exc} (gave up after {attempt} tries)") from exc
                time.sleep(min(exc.wait or 2**attempt, MAX_WAIT_SECONDS))
        raise AssertionError("unreachable")

    def _send(self, body: bytes) -> str:
        headers = {"Content-Type": "application/json", "User-Agent": "kiru-ghostline"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(self.url, data=body, headers=headers)
        try:
            with self._open(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read(300).decode("utf-8", "replace").strip()
            message = f"{self.host} answered HTTP {exc.code}: {detail}"
            if exc.code in RETRY_STATUS:
                raise _Retry(message, exc.headers.get("Retry-After")) from exc
            raise TargetError(message) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            raise _Retry(f"could not reach {self.host}: {reason}") from exc

        try:
            reply = json.loads(raw)
            text = reply["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            start = raw[:200].decode("utf-8", "replace")
            raise TargetError(f"{self.host} sent no completion: {start!r}") from exc
        usage = reply.get("usage") or {}
        self.tokens["prompt"] += usage.get("prompt_tokens") or 0
        self.tokens["completion"] += usage.get("completion_tokens") or 0
        return text or ""


class _Retry(Exception):
    def __init__(self, message, retry_after=None):
        super().__init__(message)
        # Retry-After may also be an HTTP date; fall back to backoff for that.
        self.wait = int(retry_after) if (retry_after or "").isdigit() else None
