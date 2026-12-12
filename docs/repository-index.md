# Pinned repository index (ANC-22)

Use this from the **trusted coordinator**, not a worker or an unauthenticated
endpoint. Building is explicit. Sharing with agents is [opt-in](#role-aware-context-anc-23).
The existing `reindex` and `recall` commands index history, not Git.

## Build and query

From `orchestrator/`, configure `storage.backend: postgres` in `config.yaml`
and provide `CODEFURY_DATABASE_URL` for the shared PostgreSQL database. The
first build creates two cache tables. Pass a trusted tenant and the exact
coordinator commit you want. For example, after successful publication:

```sh
rev=$(git rev-parse --verify refs/heads/codefury/project)
python -m orchestrator repo-index --tenant demo --revision "$rev"
python -m orchestrator repo-index --tenant demo --revision "$rev" --query 'create_git_bundle'
python -m orchestrator repo-index --tenant demo --revision "$rev" --references-to 'GitBundleError'
```

- JSON build results count eligible paths and distinct language/blob IDs processed
  or reused. Search returns ranked hits with commit, blob, path, line anchor,
  symbol, source excerpt, referenced names, imports and score. `--limit` is 1–100.
- `--references-to` matches a case-sensitive referenced identifier or imported
  module, not a substring. These are syntax facts, not a resolved call graph.
- Pass `--semantic` on **both** build and query to enable hybrid ranking.
  The existing FastEmbedder loads MiniLM locally (~90 MB first download).
  No hosted inference. `ORCHESTRATOR_SEMANTIC=0` disables this option. Use
  `HF_HUB_OFFLINE=1` with a pre-populated model cache for an offline run.
- Only full commit IDs are accepted. Missing snapshots fail; no nearest-branch
  or latest fallback. Older snapshots stay readable by their explicit SHA.

## Boundaries and costs

The scope is tenant, resolved coordinator repository root (same identity as the
Executor), parser/model/exclusion profile, then commit. Coordinators sharing an
index must mount the repository at the same canonical path. The caller supplies
the authorized tenant: SQL scoping is **not** user authentication or database
row-level access control. Grant DB access only to trusted processes. Excerpts
and vectors are stored in PostgreSQL; configure exclusions before indexing
sensitive code. Caches retain history and have no automatic eviction.

Git lists a complete tree at the pinned commit, ignoring replacement refs and
uncommitted files. Regular `.py`, `.pyi` and `.md` blobs up to 256 KiB are
eligible, minus default and configured critic exclusions. Binary or non-UTF-8
data yields no documents. Python AST extracts top-level functions, classes,
direct methods and module facts. Each excerpt uses up to 1,400 characters;
references are extracted from the full declaration. Broken syntax falls back to
text. Markdown uses the knowledge-doc parser and includes preamble text.

Only previously unseen blobs are read, parsed and optionally embedded. A rename
reuses the same contents; a deleted path is absent from the next manifest.
Each publication is transactional. Immutable files and snapshots are keyed in
`repo_index_v1_files` and `repo_index_v1_snapshots`. No task schema changes.
Concurrent builds can duplicate computation but cannot overwrite a snapshot.
Search streams a revision's files and keeps the top results, weighting exact
symbols, word overlap in names, snippets and paths, plus optional cosine scores.
It still scans that revision: measure larger repositories before scaling out.

## Reproduce the small benchmark

Set `TEST_POSTGRES_DSN` to a **disposable** database. From `orchestrator/`:

```sh
python scripts/benchmark_repo_index.py
python scripts/benchmark_repo_index.py --semantic
```

The script commits 13 CodeFury modules and a probe, replaces the probe's
symbol and reference, and rebuilds twice. It checks old and new lookup behavior
and prints ranks for four identifier and six natural-language queries. One
local PostgreSQL 16.2 run with cached model weights:

| Profile | Initial build | Change one | Replay | Correct first | In first three |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lexical | 136 ms | 16 ms | 12 ms | 7/10 | 8/10 |
| Lexical + MiniLM | 4,571 ms | 33 ms | 21 ms | 8/10 | 9/10 |

Both runs processed 14, then 1, then 0 blobs with no stale probe hits. Hybrid
ranking still missed the lease-renewal method in the first three. Timings
include model initialization but not download. This is a small regression
fixture, not a latency target or an estimate of performance on other projects.

## Alternatives checked in isolation

- Tree-sitter Python 0.25 preserved an earlier function when a later declaration
  was incomplete. The standard AST rejected that file. Use the text fallback for
  now; selective recovery or additional languages would justify grammar packages.
- Python LSP Server 1.15 resolved a call through an imported alias to its
  definition in another file. Our index retains the import and local call name
  separately; no language server or additional workspace is required.
- PostgreSQL pgvector 0.6.2 exact cosine ordering matched NumPy's top five for
  all ten benchmark queries over 143 stored 384-dimensional vectors across both
  revisions. That checks ranking parity only, not speed or approximate recall.
  Keep the existing NumPy scorer and avoid extension privileges at this size.

## Role-aware context (ANC-23)

Off by default. To enable, build the index for the exact worker base and set
`CODEFURY_CONTEXT_POLICY` to an absolute path to an operator-owned JSON file
**outside the checkout**. For example:

```json
{
  "tenant": "demo",
  "repo": "/srv/checkout",
  "semantic": false,
  "roles": {
    "worker": {"paths": ["src/billing", "domains/backend/repo_map.md"], "max_tokens": 1000},
    "manager": {"paths": ["src/billing"], "reports": true, "max_tokens": 1500},
    "lead": {"paths": ["domains/backend/repo_map.md"], "reports": true},
    "architect": {"paths": ["domains/PROJECT_STATE.md", "REPO_MAP.md"]}
  }
}
```

Use the same tenant, canonical absolute coordinator Git root, exclusion settings
and semantic mode as the build. Invoke `run`, `manage`, `lead` or `start` as
usual. Refresh the index after publication to share the new revision. Missing
grants deny access. Paths denote exact relative files or directories with
component boundaries, not wildcard patterns. Keep grants narrow: a map file
can itself describe other files. Do not put database credentials in the checkout.

- Workers receive the strongest authorized code match, callers, explicitly
  permitted direct-dependency reports and a matching map. Each attempt uses
  its dispatch base, not the checkout's current HEAD. PostgreSQL pins the
  evidence (even an empty result) by grant, task, revision and attempt so
  a late index cannot silently change a previously generated prompt.
- Managers prioritize reports and references. Leads prioritize domain maps.
  Architects get maps and optionally reports, not source snippets. Planning
  uses the coordinator's HEAD at the planning step. Built-in static planners
  accept the context argument but still use the supplied goals as their plan.
- Sharing a worker report requires an explicit `reports` grant. Only scoped
  successful attempts, accepted at this **exact** project revision, qualify.
  The receipt includes task ID, fencing token, tested worker SHA, goal, token
  usage and pass status, never raw worker output. No retroactive attribution
  of older reports. Workers and managers/leads only see their own domain;
  architects can read across domains if explicitly granted. The 20 most
  recent qualifying reports are considered for relevance. A concurrent move
  of the publication ref can omit a receipt rather than mislabel its revision.
- `max_tokens` (0–8192, default 1600) covers only added evidence, including
  the warning, revision and JSON records. Each UTF-8 byte is charged as one
  token, a conservative ceiling for byte-level BPE, not a provider-specific
  tokenizer. Only excerpts shrink; provenance is kept intact or omitted with
  the whole record. Each excerpt is at most 360 characters.
- Invalid policy files are configuration errors. Missing snapshots, lookup
  errors or a mismatched repository omit evidence, never substitute current
  disk contents or global vector history. Use `semantic: true` with a
  `--semantic` index and a locally available model for hybrid retrieval.

This controls additional context, not OS access. Local worker and test children
do not inherit `CODEFURY_CONTEXT_POLICY`, `CODEFURY_DATABASE_URL`, `DATABASE_URL`
or `TEST_POSTGRES_DSN` in scoped mode. A local process running under the same
OS user is **not** a tenant sandbox. Protect grants and credentials, provision
separate control-plane state for unrelated tenants (existing task IDs are
global), and run untrusted workers in isolation. The grant file is a trusted
operator input, not an identity provider. Attempt pins and receipts are durable
cache data and are not automatically evicted.
