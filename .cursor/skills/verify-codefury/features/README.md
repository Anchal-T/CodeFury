# CodeFury CLI feature map

Use the real local CLI from a disposable Git repository. Each driver invocation creates and removes its own fixture, with evidence retained outside it.

| Feature                                         | User entry point                             | Drive                                        | Observable success                                                                         |
| ----------------------------------------------- | -------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [Run one task](run-task.md)                     | `orchestrator run`                           | `drive_cli.py run`                           | Task is in review, test passes, proof file is committed, status and logs are persisted.    |
| [Coordinate workers](hierarchical-execution.md) | `orchestrator manage`, `orchestrator lead`   | `drive_cli.py manage` or `drive_cli.py lead` | Hierarchy finishes successfully and worker output is merged into the integration checkout. |
| [Epic approval](epic-approval.md)               | `orchestrator start`, `orchestrator approve` | `drive_cli.py epic`                          | Lead waits for approval, is approved, resumes, and the epic completes.                     |
| [Inspect status and logs](status-and-logs.md)   | `orchestrator status`, `orchestrator logs`   | Included in every driver journey             | Persisted task state and run events are visible through the CLI.                           |
| [Evaluation replay](eval-replay.md)             | `orchestrator eval`                          | `drive_cli.py eval`                          | Replay result is written separately and the source database stays unchanged.               |

Use the driver output and its retained JSON evidence as the current pass/fail record for each journey. A journey is verified only when its own checks pass and the scratch-repository cleanup leaves the evidence file in place.
