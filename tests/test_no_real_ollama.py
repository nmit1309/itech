"""tests/conftest.py từ chối mọi kết nối tới cổng Ollama (11434), nên pytest không phụ thuộc Ollama bật hay tắt."""

from __future__ import annotations

import socket
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

import pytest


def _guard():
    return sys.modules["conftest"]


def test_guard_refuses_ollama_port_immediately_and_records_it():
    t0 = time.perf_counter()
    with pytest.raises(URLError):
        urlopen("http://localhost:11434/api/tags", timeout=5)
    assert time.perf_counter() - t0 < 1.0
    assert _guard()._hits
    _guard()._hits.clear()   # this test reaches the port on purpose; do not fail it at teardown


def test_guard_leaves_other_ports_alone():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    try:
        socket.create_connection(srv.getsockname(), timeout=2).close()
    finally:
        srv.close()
    assert not _guard()._hits


def test_unmocked_local_status_reads_as_not_running_without_waiting():
    from smartcoach.llm import local
    from smartcoach.llm.config import load_config
    local.clear()
    t0 = time.perf_counter()
    st = local.status(load_config())   # real urlopen: the guard refuses at once, as if Ollama were off
    assert not st.ready and time.perf_counter() - t0 < 1.0
    local.clear()
    _guard()._hits.clear()
