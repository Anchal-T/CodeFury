---
name: verify-codefury
description: Verify CodeFury through its local Python CLI. Use when checking task runs, manager or lead orchestration, epic approvals, status and logs, or evaluation replay.
---

# Verify CodeFury

## Launch

CodeFury is a short-lived Python CLI, not a server. There is no service to leave running and no port or login to configure. Run every verification in an isolated Git repository. `run`, `manage`, `lead`, and epic resume initialize the SQLite schema on first use.

From `orchestrator/`, use the existing virtual environment when present:

```sh
./.venv/bin/python -m orchestrator --help
```

If the environment is absent, install the project requirements once:

```sh
cd orchestrator
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m orchestrator --help
```

On Windows, use `py -m venv .venv` and `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

The CLI help listing is the ready signal. The default `config.yaml` selects the external `zcode` agent. Do not use that for isolated verification. The supplied driver configures the bundled fake worker and a real test command, disables optional semantic memory, and makes no external model calls. A real user-selected agent CLI may contact its provider and incur cost.

## Doctor

Run this read-only check from `orchestrator/`. It verifies the installed CodeFury version, imports the full CLI and its dependencies, lists commands, and checks that Git is available:

```sh
./.venv/bin/python -c "import orchestrator; print('CodeFury', orchestrator.__version__)" && ./.venv/bin/python -m orchestrator --help && git --version
```

No database or runtime data is read or changed. If it fails, repair the Python environment or Git installation before driving a feature.

## Drive

Use the local CLI, not internal setters or test-only endpoints. The driver creates a disposable Git repository and a separate runtime directory, invokes `python -m orchestrator` as a user would, then checks persisted task state, JSONL logs, and the resulting Git or eval artifacts. It uses only the fake worker at the configured worker-process boundary.

From the repository root, choose one journey:

```sh
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py run
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py manage
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py lead
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py epic
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py eval
```

Each invocation owns a fresh fixture. It removes that fixture before exiting. For normal interactive use, the same commands are `orchestrator run`, `orchestrator manage`, `orchestrator lead`, `orchestrator start` and `orchestrator approve`, and `orchestrator eval`. On Windows, invoke the same script modes from PowerShell with `orchestrator\.venv\Scripts\python.exe` and Windows path separators. The feature map links each journey to its exact CLI flow and observable result.

## Evidence

The driver writes JSON evidence under `Path(tempfile.gettempdir()) / "codefury-verification" / "evidence"`. On Linux this is `/tmp/codefury-verification/evidence/`. The driver prints the exact evidence filename and confirms it still exists after deleting the scratch repository.

A valid proof must include the CLI action and its result, not just a final screen. The evidence records argv, working directory, exit codes, stdout/stderr, status output, log output, checks, and Git results. Run, manager, lead, and epic journeys check the committed proof file. Eval checks its comparison output, separate eval database, unchanged source database, and default worktree cleanup. Keep the evidence file; cleanup must never remove it. The fake worker is permitted only at the already-configurable worker subprocess boundary. Tests run as configured in the disposable instance; they are not replaced by mocks.

## Cleanup

The CLI and driver are synchronous. No server or background process remains. `drive_cli.py` removes only the temporary fixture it created, and retains evidence in the separate evidence directory. Do not kill processes by name. Do not delete the evidence directory during cleanup.

Manual CLI checks must also use a disposable Git repository and isolated config paths. Remove only the temporary repository and runtime directory created for that check. Keep its captured evidence.

## Helpers

`drive_cli.py` is the executable end-to-end driver. Invoke it with the virtualenv interpreter as shown above. It accepts exactly one scenario: `run`, `manage`, `lead`, `epic`, or `eval`; it prints the evidence path and cleanup result. It uses only the Python standard library plus the CodeFury project environment.

## Feature map

- [Feature index](features/README.md)
- [Run one task](features/run-task.md)
- [Coordinate workers](features/hierarchical-execution.md)
- [Plan, approve, and resume an epic](features/epic-approval.md)
- [Inspect status and logs](features/status-and-logs.md)
- [Replay an evaluation](features/eval-replay.md)
