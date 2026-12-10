"""SQLite schema and lightweight migration for the Worker Service store."""

from __future__ import annotations

import sqlite3


def initialize_schema(connection: sqlite3.Connection) -> None:
    with connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS service_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS executions (
                execution_id TEXT PRIMARY KEY,
                repo_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                request_json TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                state TEXT NOT NULL,
                allow_reuse INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                artifact_path TEXT,
                container_id TEXT,
                container_name TEXT,
                runtime_kind TEXT,
                cleanup_pending INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                started_at TEXT,
                completed_at TEXT,
                UNIQUE(repo_id, task_id, attempt)
            );
            CREATE TABLE IF NOT EXISTS workspace_reservations (
                repo_id TEXT NOT NULL,
                workspace_key TEXT NOT NULL,
                task_id TEXT NOT NULL,
                active_execution_id TEXT,
                authorized_attempt INTEGER,
                cleanup_pending INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(repo_id, workspace_key)
            );
            CREATE TABLE IF NOT EXISTS review_decisions (
                repo_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                retry INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY(repo_id, task_id, attempt)
            );
            CREATE TRIGGER IF NOT EXISTS execution_request_immutable
            BEFORE UPDATE OF execution_id, repo_id, task_id, attempt,
                             request_json, request_hash ON executions
            BEGIN
                SELECT RAISE(ABORT, 'execution request is immutable');
            END;
            """
        )
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(executions)")
        }
        for name, declaration in (
            ("runtime_kind", "TEXT"),
            ("created_at", "TEXT NOT NULL DEFAULT ''"),
            ("updated_at", "TEXT NOT NULL DEFAULT ''"),
            ("started_at", "TEXT"),
            ("completed_at", "TEXT"),
        ):
            if name not in columns:
                connection.execute(
                    f"ALTER TABLE executions ADD COLUMN {name} {declaration}"
                )
        connection.execute(
            "UPDATE executions SET created_at=COALESCE(NULLIF(created_at,''), "
            "strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
            "updated_at=COALESCE(NULLIF(updated_at,''), "
            "strftime('%Y-%m-%dT%H:%M:%fZ','now'))"
        )
