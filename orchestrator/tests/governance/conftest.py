"""Opt-in, disposable PostgreSQL and Redis services for governance checks."""

import os

import pytest


@pytest.fixture
def pg_dsn():
    dsn = os.environ.get("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN not configured")
    pytest.importorskip("psycopg")
    return dsn


@pytest.fixture
def redis_client():
    url = os.environ.get("TEST_REDIS_URL")
    if not url:
        pytest.skip("TEST_REDIS_URL not configured")
    redis = pytest.importorskip("redis")
    with redis.Redis.from_url(
        url, socket_timeout=2, socket_connect_timeout=2
    ) as client:
        yield client
