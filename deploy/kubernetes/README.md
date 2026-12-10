# CodeFury on Kubernetes (ANC-11) — cluster setup

Plain YAML manifests (no Helm). Everything workload-related lives in the
dedicated `codefury-workers` namespace; there are no cluster-scoped resources.

| File | Contents |
| --- | --- |
| `namespace.yaml` | `codefury-workers` Namespace, labelled `app.kubernetes.io/part-of=codefury`. |
| `rbac.yaml` | `codefury-controller` ServiceAccount + namespaced Role/RoleBinding (trusted runtime identity); `codefury-worker` ServiceAccount with token automount off and no permissions (workload identity). |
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

### StorageClass

The Kubernetes runtime's PVC prototype needs a provisioner that supports
`ReadWriteOnce` PVCs. kind's default StorageClass is named `standard`
(provisioner `rancher.io/local-path`)
StorageClass; verify what your cluster actually has before configuring:

```bash
kubectl --context kind-codefury get storageclass
```

If the default provisioner is named something else, use that name as
`storage_class` in the configuration below instead of `standard`.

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
    storage_class: standard
```

Use the StorageClass name verified above if it is not `standard`.

## Security model

- **Namespace boundary.** Every Job, Pod, and PVC the runtime creates lives
  in `codefury-workers`. The controller Role is namespaced (no ClusterRole),
  so even the trusted identity cannot touch other namespaces or
  cluster-scoped resources.
- **Controller identity (`codefury-controller`).** The trusted runtime
  identity, used when the controller itself runs in-cluster. In local kind
  development the controller runs out-of-cluster with kubeconfig
  credentials for context `kind-codefury`, so this ServiceAccount is unused
  locally. Its Role grants exactly what the runtime needs — `jobs` and
  `pods` (get/list/watch/create/delete), `pods/exec` (create/get, for log
  streaming and exec into running tasks), `persistentvolumeclaims`
  (get/list/watch/create/delete), and `events` (create/patch) — and
  deliberately **no** `secrets` or `configmaps` access.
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
  ConfigMaps, no API token. The PVC holds only the task workspace.
- **Ingress: none needed.** The controller reaches worker Pods through the
  API server (`pods/exec`, log reads), never over the Pod network, so the
  namespace allows no ingress at all.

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

## Teardown

```bash
kubectl --context kind-codefury -n codefury-workers delete jobs,pvc --all
kubectl --context kind-codefury delete namespace codefury-workers
kind delete cluster --name codefury
```

Deleting the namespace removes everything left in it; deleting the cluster
removes the kind nodes entirely.
