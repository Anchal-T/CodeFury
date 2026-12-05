# Coordinate workers

## Sub-features

- `manage` decomposes a manager goal into worker tasks, reviews them, and merges successful work.
- `lead` coordinates manager tasks, performs conflict reconciliation when required, and reports the domain outcome.

## How to get to it (user POV)

For a manager-level workflow, run `orchestrator manage --goal "Coordinate a verification task." --sub-goal "Write a proof file." --task-id verification-manager`. For a domain lead, run `orchestrator lead --goal "Coordinate verification." --manager-goal "Write a proof file." --domain verification --task-id verification-lead`.

## Driving it with the CodeFury CLI

Use either isolated driver mode from the repository root:

```sh
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py manage
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py lead
```

Each mode invokes the public CLI in a disposable repo with one child goal and the fake worker. The manager journey must report `final=review`; the lead journey must report `outcome=review`. The driver also checks task visibility, run logs, and that the proof file is committed or merged into `HEAD`.

## Gotchas

- Run hierarchy journeys in isolated repos. A successful manager or lead merge changes the integration checkout.
- Keep the configured test command meaningful. The driver checks the worker-created proof file both inside the test and after merge.
- Conflict reconciliation requires genuinely conflicting worker changes; the one-worker happy path does not prove that branch.
