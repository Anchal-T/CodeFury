"""One opt-in, non-streaming Chat Completions call per logical request."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256

import httpx

from orchestrator.governance.postgres_budget import Charge, PostgresBudget, UsageUnknown
from orchestrator.governance.provider_limit import RedisWindow


@dataclass(frozen=True)
class ChatPolicy:
    """Trusted config, not values from an agent. Prices are nanodollars per token."""

    role: str
    model: str
    input_ceiling: int
    max_output: int
    input_price: int
    output_price: int

    def __post_init__(self) -> None:
        if not self.role.strip() or not self.model.strip():
            raise ValueError("expected a role and model")
        if any(
            type(n) is not int or n <= 0 for n in (self.input_ceiling, self.max_output)
        ):
            raise ValueError("token ceilings must be positive integers")
        if any(
            type(n) is not int or n < 0 for n in (self.input_price, self.output_price)
        ):
            raise ValueError("prices must be non-negative integers")

    def charge(self, inputs: int, outputs: int) -> Charge:
        if (
            type(inputs) is not int
            or type(outputs) is not int
            or inputs <= 0
            or outputs < 0
        ):
            raise ValueError("invalid provider token usage")
        return Charge(
            inputs + outputs, inputs * self.input_price + outputs * self.output_price
        )


@dataclass(frozen=True)
class Completion:
    """A replay is an accounting receipt only. No prompts or answers go to storage."""

    text: str | None
    charge: Charge


class ChatGateway:
    def __init__(
        self,
        client: httpx.Client,
        budget: PostgresBudget,
        window: RedisWindow,
        policy: ChatPolicy,
    ) -> None:
        self._client = client
        self._budget = budget
        self._window = window
        self._policy = policy

    def complete(
        self, request_id: str, prompt: str, *, role: str, model: str
    ) -> Completion:
        policy = self._policy
        if (role, model) != (policy.role, policy.model):
            raise PermissionError("role/model not permitted")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("expected a nonempty prompt")
        endpoint = self._client.base_url
        if endpoint.scheme != "https" or endpoint.userinfo or endpoint.query:
            raise ValueError(
                "expected an HTTPS provider URL with credentials in headers"
            )
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": policy.max_output,
        }
        identity = json.dumps(
            [str(endpoint), self._window.key, role, body], sort_keys=True
        )
        import psycopg

        receipt = self._budget.reserve(
            request_id,
            sha256(identity.encode()).hexdigest(),
            policy.charge(policy.input_ceiling, policy.max_output),
            self._window.acquire,
        )
        if receipt is not None:
            return Completion(None, receipt)

        # The hold is durable. A timeout, malformed usage, process crash or
        # ambiguous commit must never trigger a second model call on replay.
        try:
            response = self._client.post(
                "chat/completions", json=body, follow_redirects=False
            )
            data = response.raise_for_status().json()
            usage = data["usage"]
            actual = policy.charge(usage["prompt_tokens"], usage["completion_tokens"])
            total = usage["total_tokens"]
            if type(total) is not int or total != actual.tokens:
                raise ValueError("inconsistent usage")
            self._budget.settle(request_id, actual)
        except (httpx.HTTPError, KeyError, ValueError, TypeError, psycopg.Error):
            raise UsageUnknown("confirm provider usage before reconciling") from None

        # Record a billed call even when the answer itself is unusable.
        try:
            text = data["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise TypeError
        except (KeyError, IndexError, TypeError):
            raise ValueError("usage recorded but no chat text returned") from None
        return Completion(text, actual)
