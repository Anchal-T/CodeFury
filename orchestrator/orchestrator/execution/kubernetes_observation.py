"""One identity check shared by the advisory controller and Worker recovery."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_manifests import job_name_for, safe_label_value

RESOURCE = "codefuryexecutions.codefury.io"
_LOG = logging.getLogger(__name__)


def verify_owned_labels(
    obj: Mapping[str, Any], *, service_id: str | None, execution_id: str
) -> None:
    """Raise OwnershipConflictError unless labels prove this execution's."""
    metadata = obj.get("metadata") or {}
    labels = metadata.get("labels") or {}
    if labels.get("io.codefury.managed") != "true" or (
        labels.get("io.codefury.runtime") not in (None, "kubernetes")
    ):
        raise OwnershipConflictError("object is not a managed Kubernetes execution")
    if service_id is not None and labels.get("io.codefury.service_id") != (
        safe_label_value(service_id)
    ):
        raise OwnershipConflictError("object service_id label does not match")
    if service_id is not None and labels.get("io.codefury.execution_id") != (
        safe_label_value(execution_id)
    ):
        raise OwnershipConflictError("object execution_id label does not match")
    if service_id is None and labels.get("io.codefury.execution_id") not in (
        None,
        safe_label_value(execution_id),
    ):
        raise OwnershipConflictError("object execution_id label does not match")


@dataclass(frozen=True)
class ExecutionBinding:
    service_id: str
    execution_id: str
    job_uid: str

    @property
    def name(self) -> str:
        return job_name_for(self.service_id, self.execution_id)

    def spec(self) -> dict[str, str]:
        return {
            "serviceID": self.service_id,
            "executionID": self.execution_id,
            "jobUID": self.job_uid,
        }

    def register(self, client: KubectlClient) -> None:
        if os.getenv("CODEFURY_K8S_OBSERVER") != "1":
            return
        resource = {
            "apiVersion": "codefury.io/v1alpha1",
            "kind": "CodeFuryExecution",
            "metadata": {
                "namespace": client.namespace,
                "name": self.name,
                "ownerReferences": [
                    {
                        "apiVersion": "batch/v1",
                        "kind": "Job",
                        "name": self.name,
                        "uid": self.job_uid,
                    }
                ],
            },
            "spec": self.spec(),
        }
        try:
            # Create only. Never overwrite a stale binding or adopt another UID.
            client.run(["create", "-f", "-"], input_bytes=json.dumps(resource).encode())
        except KubernetesError:
            _LOG.warning("Execution observation registration unavailable; using polling")

    def stop_hint(self, client: KubectlClient) -> bool:
        """A hint only: the caller must corroborate against live cluster state."""
        if os.getenv("CODEFURY_K8S_OBSERVER") != "1":
            return False
        try:
            resource = client.get(RESOURCE, self.name)
        except KubernetesError:
            return False
        if not resource or resource.get("spec") != self.spec():
            return False
        status = resource.get("status") or {}
        generation = resource.get("metadata", {}).get("generation")
        if not generation or status.get("observedGeneration") != generation:
            return False
        return bool(status.get("conflict")) or status.get("jobPhase") in {
            "Complete",
            "Failed",
            "Terminating",
        }


@dataclass(frozen=True)
class Observation:
    job_phase: str = "Unknown"
    pod_phase: str = "Unknown"
    conflict: str = ""

    def require_consistent(self) -> None:
        if self.conflict:
            raise OwnershipConflictError(
                f"execution identity does not match live resources ({self.conflict})"
            )


def _job_phase(job: dict | None) -> str:
    if not job:
        return "Missing"
    if job["metadata"].get("deletionTimestamp"):
        return "Terminating"
    status = job.get("status") or {}
    for cond in status.get("conditions") or []:
        if cond.get("status") == "True" and cond.get("type") in ("Failed", "Complete"):
            return cond["type"]
    return "Active" if status.get("active") else "Pending"


def observe(
    binding: ExecutionBinding,
    jobs: Iterable[dict],
    pods: Sequence[dict],
) -> Observation:
    """Pods are selected by job-name; Jobs include other names for duplicate detection."""
    job = None
    for item in jobs:
        meta = item["metadata"]
        if meta["name"] == binding.name:
            job = item
            continue
        labels = meta.get("labels") or {}
        if labels.get("io.codefury.service_id") == safe_label_value(
            binding.service_id
        ) and labels.get("io.codefury.execution_id") == safe_label_value(binding.execution_id):
            return Observation(conflict="DuplicateJob")
    if job:
        try:
            verify_owned_labels(
                job, service_id=binding.service_id, execution_id=binding.execution_id
            )
        except OwnershipConflictError:
            return Observation(conflict="JobIdentity")
        if not binding.job_uid or job["metadata"].get("uid") != binding.job_uid:
            return Observation(conflict="JobIdentity")
    if len(pods) > 1:
        return Observation(conflict="DuplicatePod")
    if not pods:
        return Observation(_job_phase(job), "Missing")
    pod = pods[0]
    try:
        verify_owned_labels(pod, service_id=binding.service_id, execution_id=binding.execution_id)
    except OwnershipConflictError:
        return Observation(conflict="PodIdentity")
    meta = pod["metadata"]
    owners = [ref for ref in meta.get("ownerReferences", []) if ref.get("controller")]
    if (
        not meta.get("uid")
        or len(owners) != 1
        or not binding.job_uid
        or (owners[0].get("kind"), owners[0].get("name"), owners[0].get("uid"))
        != ("Job", binding.name, binding.job_uid)
    ):
        return Observation(conflict="PodIdentity")
    phase = (pod.get("status") or {}).get("phase")
    if phase not in {"Running", "Succeeded", "Failed", "Pending"}:
        phase = "Unknown"
    return Observation(_job_phase(job), "Terminating" if meta.get("deletionTimestamp") else phase)
