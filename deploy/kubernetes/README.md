# CodeFury on Kubernetes (ANC-11) — cluster setup

Plain YAML manifests (no Helm). Everything workload-related lives in the
dedicated `codefury-workers` namespace. The optional observer installs a
cluster-scoped **definition**, not a cluster-wide controller or ClusterRole.

| File | Contents |
| --- | --- |
| `namespace.yaml` | `codefury-workers` Namespace, labelled `app.kubernetes.io/part-of=codefury`. |
| `rbac.yaml` | `codefury-controller` ServiceAccount + namespaced Role/RoleBinding (trusted runtime identity); `codefury-worker` ServiceAccount with token automount off and no permissions (workload identity). |
| `observer.yaml` | Optional CodeFuryExecution CRD and namespaced observer / registration permissions. |
| `networkpolicy.yaml` | Default deny-all NetworkPolicy for the namespace, plus one egress allowance: DNS (53/UDP+TCP) to `kube-system`. No ingress allowances. |

## Prerequisites

- A container runtime (Docker) to build the worker image.
- [`kind`](https://kind.sigs.k8s.io/) and `kubectl`.

Create the local cluster (context `kind-codefury`):

```bash
kind create cluster --name codefury
kubectl config use-context kind-codefury
```

All commands below pass `--context kind-codefury` explicitly so they cannot
hit the wrong cluster.

### Worker storage

Each Job pod gets private `emptyDir` volumes for the workspace and
scratch/output (sized by `workspace_size` / `ephemeral_storage`); no
PVC or StorageClass is required. By default results are copied out of the still-
running worker Pod before the Job is deleted, so a pod that dies
mid-supervisor loses its workspace (Docker parity); completed
artifacts already copied to the coordinator are durable.

For opt-in [S3 staging and publication](../../orchestrator/WORKER_SERVICE.md#shared-kubernetes-artifacts-anc-13),
rebuild the worker image and allow **only** its S3 HTTPS endpoint in your
own deployment policy. This repository does not enable public egress.
Once the supervisor uploads the completed output, the Worker Service
can recover it even if the Pod disappears before exec returns.

## Build and load the worker image

From the repository root:

```bash
docker build -f docker/worker.Dockerfile -t codefury-worker:anc11 .
kind load docker-image codefury-worker:anc11 --name codefury
```

Loading the image into kind's node image store makes it available to Pods
without a registry.

> **Known limitation (inherited from the Docker runtime):** the worker image
> contains only `git`, `pytest`, and `fake_worker` — no real agent CLI
> (claude/codex/zcode). Kubernetes jobs therefore run the `fake_worker`
> harness until the image itself grows an agent CLI.

## Apply the manifests

```bash
kubectl --context kind-codefury apply -f deploy/kubernetes/
kubectl --context kind-codefury -n codefury-workers get sa,role,rolebinding,networkpolicy
```

## Configuration

Add under `execution:` in `orchestrator/config.yaml` (field names per
ANC-11 §12), selecting the Kubernetes runtime and pointing it at this
cluster:

```yaml
execution:
  runtime: kubernetes
  kubernetes:
    context: kind-codefury
    namespace: codefury-workers
    image: codefury-worker:anc11
```


### Node-local Git cache (optional but recommended)

A DaemonSet runs one cache Pod per node serving immutable base bundles
by repository/SHA key over the Pod network:

```bash
kubectl --context kind-codefury -n codefury-workers create secret \
  generic codefury-cache-token --from-literal=token="$(openssl rand -hex 32)" \
  --dry-run=client -o yaml | kubectl --context kind-codefury apply -f -
kubectl --context kind-codefury apply -f deploy/kubernetes/git-cache-daemonset.yaml
```

The DaemonSet uses the `codefury-worker:anc12` image (build and load it
as above with that tag); `cache_port` in the runtime config must match
the DaemonSet's fixed port 8080.

The controller discovers the cache Pod on the worker Pod's node. On a
hit the worker downloads the bundle node-locally (digest-verified);
on a miss it falls back to the direct bundle transfer and best-effort
publishes the bundle into the cache (verified + atomic rename).
Eviction is LRU by access time against `CODEFURY_CACHE_MAX_BYTES`
in the DaemonSet env (default 2 GiB), bounded also by the Pod's
`emptyDir` `sizeLimit`. Cache failure never fails a task: any cache
error falls back to direct transfer. Enable/disable with
`execution.kubernetes.cache_enabled` in `orchestrator/config.yaml`.
Cache access is scoped to this namespace's trusted development use —
the bearer token is a shared secret, not multi-tenant isolation.

## Optional execution observer (ANC-18)

Use a **disposable** kind cluster with the namespace and RBAC above, kubectl
and Kubernetes 1.32 (tested API version). From the repository root:

```bash
kubectl --context kind-codefury apply -f deploy/kubernetes/observer.yaml
kubectl --context kind-codefury wait --for=condition=Established crd/codefuryexecutions.codefury.io
cd orchestrator
CODEFURY_K8S_OBSERVER_E2E=1 python -m pytest -q tests/execution/test_kubernetes_observer_e2e.py
python -m orchestrator.execution.kubernetes_observer --context kind-codefury --namespace codefury-workers
```

The test expects an empty execution namespace and admin impersonation rights.
It creates suspended Jobs, not running workloads. It checks the registrar and
observer roles, immutable binding, stale UID rejection, watch expiry, duplicate
Jobs and idempotent status. The last command runs continuously; add `--once`
for one pass. The local admin context is for testing only. For a restricted
observer use a kubeconfig context authenticated as `codefury-observer`, **not**
the Worker Service or a worker Pod. The observer can list Jobs, Pods and
bindings, watch Pods, and read/patch only the status subresource. It needs
no database connection, secrets, artifact credentials, exec or delete rights.

In another shell set `CODEFURY_K8S_OBSERVER=1` on the **Worker Service**
before starting it with the Kubernetes runtime. Inspect active bindings:

```bash
kubectl --context kind-codefury -n codefury-workers get codefuryexecutions.codefury.io
```

- After the service records the Job UID it attempts to create a binding
  named after the Job. The immutable spec contains only service ID,
  execution ID and Job UID. Job garbage collection removes the binding.
  No finalizers, worker payloads or task logs. Registration is best-effort:
  a crash in this gap can leave no projection for that Job.
- A bounded Pod watch wakes a fresh list. Disconnects, missed events and
  Job-only changes converge via periodic relists (10-second watch plus
  1-second debounce by default). A changed status is patched with atomic
  tests on CR UID and resource version. This is a snapshot, not history.
- During startup of a worker Pod, a conflict or terminal Job hint prompts
  a fresh check. A stale hint alone cannot stop a worker. Unset the flag
  or stop the observer to use normal polling. Recovery always checks live
  ownership, including duplicate Jobs/Pods and Pod controller UID; deletes
  carry a server-enforced UID precondition. Conflicts leave cleanup pending.
  Inspect the recorded and live UIDs before resolving conflicts manually.
- PostgreSQL leases, attempt fences, admission and retry limits stay with
  the coordinator. Only verified artifacts can establish worker success.
  Missing Pods, completed Jobs and lost heartbeats never authorize this
  observer to run, retry, reassign or publish anything. Ambiguous assignments
  stay pinned; this does not implement automatic cross-node failover.

## Security model

- **Namespace boundary.** Every Job and Pod the runtime creates lives
  in `codefury-workers`. The controller Role is namespaced, so the trusted
  identity cannot touch other namespaces; the sole ClusterRole exception
  is read-only RuntimeClass discovery for the ANC-24 preflight
  (`get/list/watch` on `runtimeclasses.node.k8s.io`, bound only to the
  controller ServiceAccount) — RuntimeClass is cluster-scoped and cannot
  be granted by a namespaced Role.
- **Controller identity (`codefury-controller`).** The trusted runtime
  identity, used when the controller itself runs in-cluster. In local kind
  development the controller runs out-of-cluster with kubeconfig
  credentials for context `kind-codefury`, so this ServiceAccount is unused
  locally. Its Role grants exactly what the runtime needs — `jobs` and
  `pods` (get/list/watch/create/delete), `pods/exec` (create/get, for log
  streaming and exec into running tasks) — plus `get` on the single named
  `codefury-cache-token` Secret (resourceNames-scoped, so the cache token
  can be fetched for worker Pods), and deliberately **no** other
  `secrets`, `configmaps`, or persistent-volume access.
- **Verify the restricted identity (ANC-24).** Never infer authorization
  from the operator's kubeconfig: evaluate the ServiceAccounts themselves
  with `kubectl auth can-i --as=system:serviceaccount:codefury-workers:<sa>`
  (controller: create Jobs and get the one cache Secret, but not list
  Secrets or create ClusterRoleBindings; worker: nothing at all). The
  gated suite in `tests/execution/test_kubernetes_security_e2e.py`
  (`CODEFURY_K8S_E2E=1`) automates this against the real cluster.
- **Worker identity (`codefury-worker`).** Worker Pods run under this
  ServiceAccount with `automountServiceAccountToken: false` and no
  RoleBinding: a worker Pod receives no API token and holds zero Kubernetes
  permissions, so compromised worker code cannot call the API server
  usefully.
- **Hardened worker Pods.** The Job spec the runtime submits keeps worker
  Pods non-root (the image already runs as uid 10001), without a service
  account token, and with no host access (no host namespaces, no host
  mounts).
- **No credentials in worker Pods.** No kubeconfig, no mounted Secrets or
  ConfigMaps, no API token. The pod's emptyDir volumes hold only the
  task workspace and its results.
- **Ingress: none needed.** The controller reaches worker Pods through the
  API server (`pods/exec`, log reads), never over the Pod network, so the
  namespace allows no ingress at all — except worker→cache Pod traffic on
  port 8080 (`codefury-workers-egress-cache` / `codefury-git-cache-ingress`
  policies), the sole pod-to-pod path besides DNS.

### NetworkPolicy enforcement (read before claiming isolation)

`networkpolicy.yaml` denies all ingress and all egress except DNS to
`kube-system` (port 53, UDP and TCP — required for any name resolution;
worker Pods otherwise need no egress).

A NetworkPolicy object in the API server is **not** enforcement. Policies
are only honoured by a CNI that implements them, and **kind's default
`kindnet` CNI does not enforce NetworkPolicy**: the manifest applies
cleanly, but traffic is not actually filtered. Before claiming network
isolation on a kind cluster you must install an enforcing CNI (e.g.
Calico or Cilium) in place of/alongside kindnet.

Verify enforcement with a probe, not by inspecting the policy object: run a
throwaway Pod in `codefury-workers` and attempt egress that the policy
should block (e.g. DNS to a resolver outside `kube-system`, or a connection
to a Pod in another namespace). The attempt must fail/time out. Under
kindnet it will succeed — that proves the policy is stored but unenforced.
The gated probe tests in `tests/execution/test_kubernetes_security_e2e.py`
run exactly these checks under `CODEFURY_K8S_CNI_ENFORCED=1` once Cilium or
Calico is installed; worker Pods get no artifact-storage egress exception
at all — object storage is the controller's path, never the worker Pods'.

### Optional gVisor sandbox (ANC-24)

`runtimeclass-gvisor.yaml` defines the `gvisor` RuntimeClass (`runsc`
handler). It only takes effect on nodes where the runsc runtime is
installed; applying the manifest alone changes nothing. Enable it via
`execution.kubernetes.runtime_class: gvisor`, and set
`require_runtime_class: true` to make the controller fail explicitly before
the first Job when the class is unavailable instead of silently running
worker Pods on the default runtime. The gated probe test
(`CODEFURY_K8S_GVISOR=1`) runs a worker-labelled Pod under the class and
execs a command inside the sandbox.

## Teardown

```bash
kubectl --context kind-codefury -n codefury-workers delete jobs,pvc --all
kubectl --context kind-codefury delete namespace codefury-workers
kind delete cluster --name codefury
```

Deleting the namespace removes everything left in it; deleting the cluster
removes the kind nodes entirely.
