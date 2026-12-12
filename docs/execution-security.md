# Execution security (ANC-24): authenticated private cloud deployment

CodeFury's first cloud boundary is deliberately small: authenticated HTTPS
between the coordinator and Worker Services, standard TLS verification,
scoped static bearer tokens, hardened Kubernetes worker Pods, and explicit
failures instead of silent fallbacks. It targets a **private trusted
deployment**. It is not public multi-tenant readiness: there is no user
identity system, no per-tenant isolation, and no certificate automation.

## Service authentication

The Worker Service (`orchestrator/execution/worker_service.py`) keeps its
existing `X-CodeFury-Service-ID` fencing checks and adds scoped bearer
authentication on every endpoint, `GET /health` included (it discloses
service identity and capacity, so it is not public when authentication is
enabled; in loopback development mode with no tokens configured it stays
open):

| Scope | Endpoints |
|---|---|
| `execute` | `POST /executions`, `PUT /bases/{sha}`, `POST /executions/{id}/cancel` |
| `read` | `GET /health`, `GET /bases/{sha}`, `GET /executions/{id}`, `.../result`, `.../bundle` |
| `review` | `POST /reviews` |

Tokens come from the environment, never from config files:

- `CODEFURY_WORKER_TOKEN` — full coordinator token (all scopes).
- `CODEFURY_WORKER_READ_TOKEN` — optional read-only token for status/result
  observers; it cannot submit, cancel, upload bases, or resolve reviews.

Tokens are compared in constant time (`hmac.compare_digest`). Missing or
invalid credentials get `401`; a valid token without the needed scope gets
`403`. The tokens are also scrubbed from worker/test subprocess
environments (`worker_environment()` in `execution/runner.py`, alongside
the context-policy grants and database URLs it already withheld), so task
code executing on a worker host cannot simply inherit them — including
per-endpoint `token_env` names configured in YAML, which
`WorkerEndpointCredentials.env_names_to_scrub()` supplies to the runner.
Graph-layer `run_tests` callers currently scrub only the default names;
that residual is tracked as follow-up. Pre-built `httpx.Client` injection
into `RemoteExecutor`/`NodeRegistry` is refused for non-loopback endpoints,
so TLS/token handling stays with the credentials type; loopback test
harnesses may still inject. With no tokens configured the service runs in loopback development
mode (identity fencing only), and `main()` refuses to start such a service
on a non-loopback host. Request bodies are capped (`--max-request-bytes`,
default 16 MiB; `--max-bundle-bytes` for base uploads, default 256 MiB)
with `413` responses, and HTTP error details are secret-redacted before
they leave the service (`orchestrator/execution/redaction.py`).

## TLS and endpoint rules

One rule set (`orchestrator/execution/service_auth.py`) governs the single
`remote` executor, every distributed `nodes:` entry, and health probes:

- `https://` is accepted for any host, always with standard certificate
  verification against the system CA store or an explicit `tls_ca_file`.
  Disabling verification is rejected at construction.
- Plain `http://` is accepted only for `localhost`, `127.0.0.1`, and `::1`.
- Non-loopback endpoints require a service token; startup fails fast naming
  the environment variable to set.
- URLs must be bare origins: no embedded credentials, path, query, or
  fragment.

Run the Worker Service behind TLS by passing raised certificates:

```bash
CODEFURY_WORKER_TOKEN='…' python -m orchestrator.execution.worker_service \
  --repo-root … --repo-id … --config … \
  --host 0.0.0.0 --port 8765 \
  --ssl-certfile /etc/codefury/worker.crt --ssl-keyfile /etc/codefury/worker.key
```

A non-loopback bind without both a token and TLS certificates is refused.
Point the coordinator at it with (token via environment, never in YAML):

```yaml
execution:
  executor: remote
  remote_url: https://worker.internal:8765
  remote_token_env: CODEFURY_WORKER_TOKEN
  # remote_tls_ca_file: /etc/codefury/ca.pem   # only for a private CA
```

Distributed nodes carry the same fields per node (`token_env`,
`tls_ca_file`). A private CA is fine; an invalid or self-signed-without-CA
certificate is rejected by normal verification — there is intentionally no
"insecure" escape hatch.

## Kubernetes: restricted identity, sandbox, network

The manifests in `deploy/kubernetes/` already keep worker Pods
permissionless (`automountServiceAccountToken: false`, no RoleBinding),
non-root, capability-free, and on `emptyDir` volumes only. ANC-24 adds:

- **Verify the restricted controller identity, not kubeconfig.** The
  in-cluster `codefury-controller` ServiceAccount's Role is namespaced and
  limited to Jobs/Pods/Pod exec plus `get` on the single named
  `codefury-cache-token` Secret; the sole ClusterRole exception is
  read-only RuntimeClass discovery (`get/list/watch` on `runtimeclasses`),
  which the `require_runtime_class` preflight needs because RuntimeClass
  is cluster-scoped. Check the *effective* permissions with
  impersonation before trusting a deployment:

  ```bash
  kubectl --context <ctx> -n codefury-workers auth can-i create jobs.batch \
    --as=system:serviceaccount:codefury-workers:codefury-controller
  kubectl --context <ctx> -n codefury-workers auth can-i list secrets \
    --as=system:serviceaccount:codefury-workers:codefury-controller   # must be "no"
  kubectl --context <ctx> -n codefury-workers auth can-i get secrets/codefury-cache-token \
    --as=system:serviceaccount:codefury-workers:codefury-worker       # must be "no"
  ```

  The gated suite in `tests/execution/test_kubernetes_security_e2e.py`
  automates these checks.

- **gVisor (optional).** `runtimeclass-gvisor.yaml` names the `gvisor`
  RuntimeClass (`runsc` handler). It takes effect only on nodes where the
  runsc runtime is installed. Enable it in config:

  ```yaml
  execution:
    kubernetes:
      runtime_class: gvisor
      require_runtime_class: true   # fail explicitly when unavailable
  ```

  With `require_runtime_class: true` the runtime checks the cluster for the
  class before the first Job and refuses to run worker Pods without the
  sandbox; `false` (default) uses the class when named, without a preflight.

- **NetworkPolicy enforcement needs an enforcing CNI.** `networkpolicy.yaml`
  is deny-by-default with narrow exceptions (DNS to `kube-system`, worker→
  Git-cache on 8080). There is deliberately no artifact-storage egress
  exception: object storage is reached by the controller (out-of-cluster or
  under its own separate policies), never by worker Pods. Kind's default
  `kindnet` CNI *stores* these policies
  but does not enforce them. Install Cilium or Calico before claiming
  isolation, then verify with probes (the gated e2e test does exactly this
  under `CODEFURY_K8S_CNI_ENFORCED=1`): DNS resolves, while the Kubernetes
  API, cloud metadata (`169.254.169.254`), and arbitrary internet egress
  from a worker Pod are unreachable.

## What a worker Pod can and cannot reach (audit summary)

Cannot: the Kubernetes API (no token mounted, no RBAC, denied egress), other
namespaces' caches (cache egress is label- and port-scoped to this
namespace's cache Pods), integration-branch credentials (held only by the
controller, never mounted into worker Pods), artifact storage (controller-
only egress), or the host filesystem (no `hostPath`, host namespaces off;
volumes are per-execution `emptyDir`).

Can: DNS, the node-local Git cache on 8080 with the per-cache bearer token,
and its own workspace/scratch volumes. Residual risks to know before going
further: the cache token is shared by all worker Pods of a cache service
(readable by the short-lived init container that fetches the base bundle,
then deleted), so a compromised worker can read any bundle that cache holds
during that window; and static bearer tokens have no rotation/revocation
story beyond redeploying the environment. Both are acceptable for a private
trusted deployment and documented here rather than solved silently.

## Resource and size containment

Kubernetes resource requests/limits come from
`execution.kubernetes` config and are clamped per request; workspace and
scratch are size-limited `emptyDir` volumes. Worker Service request and
bundle bodies are capped as described above; S3 artifact publication keeps
its existing 64 MiB cap. PostgreSQL, Kafka, Redis, Git, and Kubernetes
execution mechanisms are unchanged by this boundary.

## Running the real-cluster tests

```bash
CODEFURY_K8S_E2E=1 TEST_POSTGRES_DSN=… pytest -q \
  orchestrator/tests/execution/test_kubernetes_security_e2e.py
# add CODEFURY_K8S_CNI_ENFORCED=1   on a Cilium/Calico cluster
# add CODEFURY_K8S_GVISOR=1         on a cluster with runsc nodes
```

Without those variables the cluster tests skip individually with the reason
printed; a green local run is **not** evidence of cluster enforcement.
