# Inspect status and logs

## Sub-features

- `status` renders persisted tasks and their current states from SQLite.
- `logs` prints the newest JSONL run log; `logs --tail N` follows it until interrupted.

## How to get to it (user POV)

Run these read-only commands from `orchestrator/` after a task has completed:

```sh
./.venv/bin/python -m orchestrator status --config config.yaml
./.venv/bin/python -m orchestrator logs --config config.yaml
```

For a quiet database, `status` reports that no tasks have run. For no log files, `logs` reports that no logs exist. Avoid `logs --tail` in an unattended check because it follows continuously.

## Driving it with the CodeFury CLI

Use any isolated driver journey, for example:

```sh
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py run
```

The driver captures the actual `status` and `logs` command output after the user-path task run. Proof requires the task ID and state in `status`, plus both `task_start` and `task_end` events in the log output. The generated JSON also preserves each command's exit code and output.

## Gotchas

- `status` and `logs` read paths relative to the selected config file.
- `logs --tail N` does not exit on its own. Do not use it for a one-shot proof.
- Check status and logs in the same isolated config used for the feature run; the default config may point at unrelated local data.
