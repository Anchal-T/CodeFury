# Execution timeline (optional, local development)

See which dispatches made it to a worker and how each attempt finished, even
if the broker was offline at the time. This is a read model. Nothing in the
scheduler, worker, lease or dispatch path imports Kafka or waits for it.

## Try it

Use a **disposable** CodeFury PostgreSQL database initialized by a distributed
coordinator (`storage.backend: postgres`, `execution.executor: distributed`).
Use a dedicated local broker and topic for this database. Do not point different
databases at the same topic or move a database to an empty broker: publication
receipts belong to this stream. The local broker uses plaintext, not cloud auth.

From `orchestrator/`, with the normal environment activated:

```sh
python -m pip install -r requirements-kafka.txt
export CODEFURY_DATABASE_URL=postgresql://localhost/codefury
export CODEFURY_KAFKA_SERVERS=127.0.0.1:9092
# In separate shells using the same environment:
python -m orchestrator.execution.timeline publish
python -m orchestrator.execution.timeline consume
```

Start one local Kafka KRaft broker, e.g. with the Apache Kafka 4.0.0 binary
distribution and a fresh log directory. Use a local-only configuration for
`config/server.properties` (listeners bound to loopback, advertised address
matching the client, single node, auto topic creation enabled).

```sh
bin/kafka-storage.sh format --standalone -t "$(bin/kafka-storage.sh random-uuid)" -c config/server.properties
bin/kafka-server-start.sh config/server.properties
```

Format **once**, never on restart. If auto creation is off, create
`codefury.execution.v1` with one partition, replication factor 1 and delete
retention, not compaction. Stop clients with Ctrl+C. To inspect a distributed
task and replay retained messages in a separate view:

```sh
python -m orchestrator.execution.timeline status
python -m orchestrator.execution.timeline show --repo-id /absolute/path/to/repo --task-id task-1
# New shell; choose a previously unused group to start at earliest retained.
python -m orchestrator.execution.timeline consume --group replay-1
# From another shell:
python -m orchestrator.execution.timeline status --group replay-1
python -m orchestrator.execution.timeline show --group replay-1 --repo-id /absolute/path/to/repo --task-id task-1
```

`status` counts committed source facts, those without a broker receipt
(`unpublished`) and those missing from this group's view (`unprojected`).
These are **not** partition offsets: duplicates do not inflate the counts.
The CLI initializes its own two tables and index, so it needs DDL permission
as well as SELECT on the coordinator's two source tables.

## Guarantees and limits

* **Source:** retained dispatch intents, acknowledgements or rejections, and
  linked terminal assignment states (succeeded, failed, cancelled, timed out).
  No transient claims, merge events, local-only executions or uncommitted work.
  Re-reading committed rows avoids a new dual write and timestamp-cursor races.
  Keep the source rows until publication. The reader never selects request or
  result payloads, error details or credentials.
* **Identity:** schema v1 uses the dispatch UUID plus event kind. A SHA-256 of
  the JSON pair [repository ID, task ID] keys all attempts to the same
  partition. The request has no separate run ID. The key avoids sending local
  paths and task names; it is not an authorization mechanism.
* **At least once:** one relay, 100 events per batch, one in-flight send at a
  time with all-replica ACK. A separate PostgreSQL receipt follows that ACK.
  Process death between the two can repeat an event. No database transaction
  spans network I/O. Transient Kafka failures back off from 1 to 30 seconds.
* **Replay:** the consumer commits its offset only after inserting a durable
  (group, event ID) row. Replaying it is a no-op. Ordering is per partition,
  not global; the view sorts by attempt then lifecycle phase, not arrival time
  or wall clock. Invalid schemas stop consumption without offset advancement;
  investigate before restarting. A new group rebuilds only retained history.
* **Cost:** two optional processes plus one local broker, a scan of retained
  source rows every two idle seconds, one receipt per fact and one row per fact
  per group. Use only for modest development histories. One broker is not HA;
  losing its data or expiring a record before consumption can leave a gap.

## Verify

```sh
# Set TEST_POSTGRES_DSN and TEST_KAFKA_BOOTSTRAP_SERVERS for the local services.
pytest -q tests/execution/test_timeline.py
```

The integration test uses a unique schema and topic (requires create/delete
permissions), simulates an unreachable broker, retries an acknowledged event
without a receipt, and interrupts consumption before and after the database
insert but before offset commit. Four deliveries yield three distinct events
in both the original and replay groups.

Local CLI check with PostgreSQL 16.2, Kafka 4.0.0 KRaft and kafka-python 2.3.3:
both clients started offline. A request, acknowledgement and successful
assignment committed while the broker was unavailable. Status went from
`source=3, unpublished=3, unprojected=3` to `3, 0, 0` when the broker started,
without restarting either client. A fresh group reproduced the same three
`show` lines. This is a recovery check, not a throughput benchmark.
