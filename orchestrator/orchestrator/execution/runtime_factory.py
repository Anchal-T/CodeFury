"""Construct the configured execution runtime without changing Executor wiring."""

from __future__ import annotations

from orchestrator.config import ExecutionConfig
from orchestrator.execution.docker_runtime import DockerRuntime
from orchestrator.execution.kubernetes_runtime import KubernetesRuntime
from orchestrator.execution.process_runtime import ProcessRuntime
from orchestrator.execution.runner import Runner


def build_runtime(
    execution: ExecutionConfig, *, runner: Runner
) -> ProcessRuntime | DockerRuntime | KubernetesRuntime:
    if execution.runtime == "process":
        return ProcessRuntime(scrub_env_names=execution.credential_env_names())
    if execution.runtime == "docker":
        if not callable(getattr(runner, "build_args", None)):
            raise ValueError(
                "execution.runtime=docker requires a runner with build_args()"
            )
        return DockerRuntime(docker_config=execution.docker)
    if execution.runtime == "kubernetes":
        if not callable(getattr(runner, "build_args", None)):
            raise ValueError(
                "execution.runtime=kubernetes requires a runner with build_args()"
            )
        return KubernetesRuntime(kubernetes_config=execution.kubernetes)
    raise ValueError(f"unknown execution.runtime {execution.runtime!r}")
