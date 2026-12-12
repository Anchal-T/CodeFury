# One governed model call (ANC-20)

`ChatGateway.complete` is an opt-in Python entry point for one non-streaming,
text-only, OpenAI-compatible Chat Completions request. It does **not** intercept
arbitrary coding CLIs: one process can make many hidden provider calls. The
existing runner, local BudgetTracker, task state and worker slot admission are
unchanged. No Redis dependency or service is added to a default install.

## Try it without a model or API key

From `orchestrator/`, install the normal requirements and optionally
`python -m pip install redis==6.4.0`. Point `TEST_POSTGRES_DSN` and
`TEST_REDIS_URL` at **disposable local** services. PostgreSQL needs permission
to create two tables. Run `python -m pytest -q tests/governance`; integration
cases skip without those variables. This example uses only a fake HTTP transport.

```python
import os
from uuid import uuid4
import httpx
import redis
from orchestrator.governance.chat_gateway import ChatGateway, ChatPolicy
from orchestrator.governance.postgres_budget import Charge, PostgresBudget
from orchestrator.governance.provider_limit import RedisWindow

def fake(request):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    })

run = uuid4().hex  # Fresh demo only. Reuse the same run ID across restarts.
budget = PostgresBudget(os.environ["TEST_POSTGRES_DSN"], run, Charge(10, 34))
policy = ChatPolicy("worker", "fixture", input_ceiling=8, max_output=2,
                    input_price=3, output_price=5)
with redis.Redis.from_url(os.environ["TEST_REDIS_URL"], socket_timeout=1,
                          socket_connect_timeout=1) as cache, httpx.Client(
    base_url="https://fixture.invalid/v1/", transport=httpx.MockTransport(fake),
    trust_env=False,
) as http:
    window = RedisWindow(cache, "fixture:" + run, requests=1, window_ms=60000)
    gateway = ChatGateway(http, budget, window, policy)
    for _ in range(2):
        print(gateway.complete("task-1:call-1", "hello", role="worker", model="fixture"))
```

The first result contains `"ok"` and a charge of 4 tokens / 14 nanodollars.
The second contains the same receipt and `text=None`. No second model request
or Redis slot. Persist any needed answer separately: neither prompt nor answer
is stored in the ledger.

## Operating contract

- The trusted coordinator chooses the budget scope (one bounded run), stable
  logical call ID, authenticated role, permitted model and scoped HTTP client.
  Don't expose them to prompt text. Use a dedicated HTTPS base URL, credentials
  in headers, finite timeouts and no retries or rerouting. Policy checks are
  not user authentication.
- Specify the provider's **enforced maximum input**, including framing, not an
  estimate. Reserve it plus the requested output cap before dispatch. This
  intentionally trades utilization for safety. Supply fixed integer prices in
  nanodollars per token (1 USD = 1,000,000,000). Variable rates, extra fees
  and providers without hard input limits are out of scope. A misconfigured
  bound can overspend; valid reported overruns are charged in full, not clipped.
- All coordinators share the same PostgreSQL schema and caps. A per-scope row
  lock serializes reservations and settlements. Each admission sums prior calls
  in that scope, counting unresolved calls at their full hold. Only a short
  Redis check, never provider I/O, runs under the lock. PostgreSQL commits the
  reservation before dispatch. Redis admission and PostgreSQL commit are not
  one transaction: a failed commit may waste a rate slot.
- Use one stable provider/account alias across **all** runs sharing a quota,
  never an API key. The Redis Lua check counts admissions per fixed window
  starting on first use, not a sliding rate. Use bounded client retries and
  a dedicated no-eviction Redis store. An unavailable or inconsistent limiter
  fails closed; losing Redis data can reset a window early. Keep admission
  paused for a full window after data loss. PostgreSQL holds are unaffected.

## Retry and recovery

Reuse the same scope, call ID and payload. A changed request under an existing
ID fails. A rate or budget refusal leaves no new reservation. On timeout, missing
usage, process death or ambiguous commit, **never invent a fresh ID**: replay
either returns a settled receipt or reports `UsageUnknown` for an outstanding
hold. There is no automatic expiry. Only after the original caller has stopped
and the provider confirms billing should an operator call
`budget.settle(request_id, Charge(tokens, nanodollars))`. Use zero only for a
confirmed unbilled request. Identical settlements are safe; conflicts fail.

The existing HTTPX transport suffices for one provider and exposes usage and
retry behavior directly to deterministic tests. Revisit LiteLLM if a second
provider needs translation; no extra proxy, secrets service or task queue here.
