"""Mutable per-execution Kubernetes session state shared by runtime/recovery."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class KubernetesSession:
    job_name: str
    namespace: str
    execution_id: str
    service_id: str | None
    labels: dict[str, str]
    artifact_dir: Path
    temp_dir: tempfile.TemporaryDirectory[str]
    job_uid: str = ""
    pod_name: str = ""
    pod_uid: str = ""
    cleaned: bool = False
    checkpoint_summary: str | None = None
