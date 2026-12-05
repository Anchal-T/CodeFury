# Plan, approve, and resume an epic

## Sub-features

- Plan an epic and create leads in `pending_approval`.
- Approve a lead through the explicit human checkpoint.
- Resume the epic and finalize it after approved leads finish.

## How to get to it (user POV)

Start with `orchestrator start --epic "Create a verification proof." --domain-goal "Write a proof file:verification" --task-id verification-epic`. The command plans work but does not execute it. Approve the exact lead ID printed by that command with `orchestrator approve` followed by that ID, then run `orchestrator start` to resume.

## Driving it with the CodeFury CLI

From the repository root:

```sh
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py epic
```

The driver plans an epic, reads the pending lead ID from CLI output, approves that lead, resumes the epic, then checks the final report, task tree, logs, and merged proof file. It keeps the database and Git repo in a disposable fixture.

## Gotchas

- `start --epic` is planning-only. A pending-approval result is expected until a lead is approved.
- `start` without `--epic` resumes the latest unfinished epic. Use a fresh fixture to avoid resuming unrelated state.
- A successful plan alone does not prove approval, resume, or finalization. Drive all three public CLI actions.
