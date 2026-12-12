"""Optional lifecycle relay, replay consumer and timeline inspection CLI."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import closing

from orchestrator.execution.timeline_store import TimelineStore, decode, task_key

TOPIC = "codefury.execution.v1"
GROUP = "codefury.timeline.v1"


def publish_batch(store: TimelineStore, producer, topic: str = TOPIC) -> int:
    """A crash between broker ACK and publication receipt yields a duplicate."""
    events = store.pending()
    for event in events:
        producer.send(
            topic,
            key=event["task_key"].encode(),
            value=json.dumps(event).encode(),
        ).get(timeout=10)
        store.published(event["event_id"])
    return len(events)


def make_producer(servers: str):
    from kafka import KafkaProducer

    return KafkaProducer(
        bootstrap_servers=servers,
        acks="all",
        max_block_ms=5000,
        request_timeout_ms=5000,
        delivery_timeout_ms=8000,
    )


def make_consumer(servers: str, group: str, topic: str = TOPIC):
    from kafka import KafkaConsumer

    return KafkaConsumer(
        topic,
        bootstrap_servers=servers,
        group_id=group,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        max_poll_records=1,
    )


def project_once(store: TimelineStore, consumer, group: str) -> bool:
    """On any error close and recreate this consumer, never poll past a failure."""
    from kafka.structs import OffsetAndMetadata

    for partition, messages in consumer.poll(timeout_ms=1000, max_records=1).items():
        for message in messages:
            event = decode(message.key, message.value)
            store.record(group, event)
            consumer.commit({partition: OffsetAndMetadata(message.offset + 1, "", -1)})
            return True
    return False


def follow(store: TimelineStore, servers: str, group: str, *, publish: bool) -> None:
    """Recreate clients after transient failures, including offline startup."""
    from kafka.errors import CommitFailedError, KafkaError

    delay = 1
    while True:
        try:
            client = make_producer(servers) if publish else make_consumer(servers, group)
            with closing(client):
                while True:
                    if publish:
                        if not publish_batch(store, client):
                            time.sleep(2)
                    else:
                        project_once(store, client, group)
                    delay = 1
        except KafkaError as exc:
            if not exc.retriable and not isinstance(exc, CommitFailedError):
                raise
            print(f"{type(exc).__name__}; retrying in {delay}s", file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(30, delay * 2)


def main() -> None:
    import psycopg
    from psycopg.rows import dict_row

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["publish", "consume", "status", "show"])
    parser.add_argument("--group", default=GROUP, help="fresh group = independent replay")
    parser.add_argument("--repo-id", help="the coordinator's absolute repository path")
    parser.add_argument("--task-id")
    args = parser.parse_args()
    if not args.group.strip():
        parser.error("--group must not be blank")
    if args.action == "show" and not (args.repo_id and args.task_id):
        parser.error("show requires --repo-id and --task-id")
    dsn = os.environ.get("CODEFURY_DATABASE_URL")
    if not dsn:
        parser.error("set CODEFURY_DATABASE_URL to the coordinator database")
    servers = os.environ.get("CODEFURY_KAFKA_SERVERS", "127.0.0.1:9092")
    if args.action in ("publish", "consume"):
        try:
            import kafka  # noqa: F401
        except ImportError:
            parser.error("install requirements-kafka.txt to use the Kafka relay")

    with psycopg.connect(dsn, autocommit=True, row_factory=dict_row) as db:
        store = TimelineStore(db)
        if args.action in ("publish", "consume"):
            follow(store, servers, args.group, publish=args.action == "publish")
        elif args.action == "status":
            print(json.dumps(store.lag(args.group)))
        else:
            key = task_key(args.repo_id, args.task_id)
            for row in store.history(args.group, key):
                print(json.dumps(row, default=str))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
