"""Namespaced status-only CodeFuryExecution controller. No scheduler or DB writes."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from collections import defaultdict
from threading import Timer

from orchestrator.execution.cli_runner import AgentCliRunner
from orchestrator.execution.kubernetes_client import KubectlClient, KubernetesError
from orchestrator.execution.kubernetes_observation import (
    RESOURCE,
    ExecutionBinding,
    Observation,
    observe,
)

_LOG = logging.getLogger(__name__)


class ExecutionObserver:
    def __init__(self, client: KubectlClient) -> None:
        self.client = client

    def reconcile(self) -> int:
        """Relist, not event replay. A lost watch or conflict is safe to retry."""
        resources = self.client.list(RESOURCE)
        if not resources:
            return 0
        jobs = self.client.list("Job")
        pods = defaultdict(list)
        for pod in self.client.list("Pod"):
            labels = pod["metadata"].get("labels") or {}
            if name := labels.get("job-name"):
                pods[name].append(pod)
        writes = 0
        failed = False
        for resource in resources:
            meta, spec = resource["metadata"], resource["spec"]
            if meta.get("deletionTimestamp"):
                continue
            ref = ExecutionBinding(spec["serviceID"], spec["executionID"], spec["jobUID"])
            view = (
                observe(ref, jobs, pods[ref.name])
                if ref.name == meta["name"]
                else Observation(conflict="Binding")
            )
            desired = {
                "observedGeneration": meta["generation"],
                "jobPhase": view.job_phase,
                "podPhase": view.pod_phase,
                "conflict": view.conflict,
            }
            if desired == resource.get("status"):
                continue
            # Test both identity and freshness atomically on the status subresource.
            patch = [
                {"op": "test", "path": "/metadata/uid", "value": meta["uid"]},
                {
                    "op": "test",
                    "path": "/metadata/resourceVersion",
                    "value": meta["resourceVersion"],
                },
                {"op": "add", "path": "/status", "value": desired},
            ]
            try:
                self.client.run(
                    [
                        "patch",
                        RESOURCE,
                        meta["name"],
                        "--subresource=status",
                        "--type=json",
                        "-p",
                        json.dumps(patch),
                        "-o",
                        "name",
                    ]
                )
                writes += 1
            except KubernetesError:
                # Continue past one deleted, changed or otherwise unpatchable CR.
                failed = True
        if failed:
            raise KubernetesError("status update failed; relist required")
        return writes

    def watch_once(self) -> None:
        """A bounded Pod watch as a wake-up hint; Job-only changes use resync."""
        client = self.client
        args = [
            client.kubectl_bin,
            "--context",
            client.context,
            "-n",
            client.namespace,
            "get",
            "pods",
            "-l",
            "io.codefury.managed=true",
            "--watch-only",
            "-o",
            "name",
        ]
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            # Reap kubectl and any credential-helper children using the same
            # cross-platform process-tree cleanup as the CLI runner.
            runner = AgentCliRunner()
            timer = Timer(client.timeout_s, runner.kill_tree, args=(proc.pid,))
            timer.start()
            try:
                assert proc.stdout is not None
                proc.stdout.readline()  # EOF, expiry or event all trigger a fresh list.
            finally:
                timer.cancel()
                timer.join()
                if proc.poll() is None:
                    runner.kill_tree(proc.pid)

    def run(self) -> None:
        while True:
            try:
                self.reconcile()
                self.watch_once()
            except (KubernetesError, OSError):
                _LOG.warning("Observation interrupted; retrying from a fresh list")
            time.sleep(1)  # coalesce bursts and bound retries on denied watches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    observer = ExecutionObserver(KubectlClient(context=args.context, namespace=args.namespace))
    if args.once:
        print(f"Status updates: {observer.reconcile()}")
    else:
        observer.run()


if __name__ == "__main__":
    main()
