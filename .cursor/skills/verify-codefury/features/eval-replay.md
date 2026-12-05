# Replay an evaluation

## Sub-features

- Load a read-only snapshot of a prior run database.
- Replay selected level-0 tasks into a separate evaluation database and namespaced worktrees.
- Render and optionally write a task comparison report.

## How to get to it (user POV)

After a task has run with the default config, use `orchestrator eval --from-db data/orchestrator.db --task verification-run --out evaluation.json`. Use `--task` or `--limit` to narrow replay work, and `--repo` to choose another target repository.

## Driving it with the CodeFury CLI

From the repository root:

```sh
./orchestrator/.venv/bin/python .cursor/skills/verify-codefury/scripts/drive_cli.py eval
```

The driver first creates a source task through `run`, hashes the source database, invokes `eval` against that task, and checks the comparison result, JSON report, separate evaluation database, and unchanged source database. The default eval flow removes its namespaced worktree and branch before returning. The source and evaluation databases live only in the disposable fixture.

## Gotchas

- Evaluation requires at least one selected level-0 task with a report. An empty source database has nothing to replay.
- The CLI writes to `eval.db` beside the configured live database. Keep the config path isolated.
- The driver checks that the source database bytes are unchanged; do not replace that assertion with the comparison table alone.
