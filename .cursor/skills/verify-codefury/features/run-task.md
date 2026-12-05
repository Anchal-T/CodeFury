# Run one task

## Sub-features

- Submit one task through the worker loop.
- Check the configured test command.
- Persist the report, token use, task status, log events, and committed branch.

## How to get to it (user POV)

Run `orchestrator run --goal "Write a verification proof file."`. The CLI generates a task ID unless `--task-id` is supplied. It reads its config from `config.yaml` by default and creates the SQLite database on first use.

## Driving it with the CodeFury CLI

From the repository root, run the isolated user-path proof:

```sh
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py run
```

The driver invokes `python -m orchestrator run` with a real temporary Git repo, separate runtime paths, a configured fake worker subprocess, and a test that checks the worker-created file. It then invokes `status` and `logs` and verifies the committed worker branch before deleting the fixture.

## Gotchas

- The default config invokes `zcode`; use the driver instead of the default agent for offline verification.
- The default pytest command treats exit code 5 (no tests collected) as passing. The driver installs a test command that asserts the expected file and content.
- The run branch remains available for review. The driver records its commit and removes the whole disposable Git repo afterward.
