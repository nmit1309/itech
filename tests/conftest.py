"""Chốt chặn: không test nào được gọi Ollama thật (cổng 11434).

Mọi kết nối socket tới cổng 11434 bị từ chối ngay (như khi Ollama tắt, nhưng không chờ timeout), nên thời gian chạy
pytest không phụ thuộc Ollama đang bật hay tắt. Test nào thử kết nối thì bị đánh trượt khi kết thúc, kể cả khi code
nuốt lỗi kết nối (ví dụ local.status trả "không chạy"): test phải mock HTTP (FakeHTTP) hoặc local.status.
"""

from __future__ import annotations

import socket

import pytest

OLLAMA_PORT = 11434
_hits: list = []
_orig_connect = socket.socket.connect
_orig_connect_ex = socket.socket.connect_ex
_orig_create_connection = socket.create_connection


def _is_ollama(addr) -> bool:
    try:
        return int(addr[1]) == OLLAMA_PORT
    except (TypeError, ValueError, IndexError):
        return False


def _refuse(addr):
    _hits.append(addr)
    raise ConnectionRefusedError(f"tests may not reach Ollama at {addr} (tests/conftest.py)")


def _connect(self, addr):
    if _is_ollama(addr):
        _refuse(addr)
    return _orig_connect(self, addr)


def _connect_ex(self, addr):
    if _is_ollama(addr):
        _hits.append(addr)
        return 10061   # WSAECONNREFUSED / ECONNREFUSED-like
    return _orig_connect_ex(self, addr)


def _create_connection(address, *args, **kwargs):
    if _is_ollama(address):
        _refuse(address)
    return _orig_create_connection(address, *args, **kwargs)


socket.socket.connect = _connect
socket.socket.connect_ex = _connect_ex
socket.create_connection = _create_connection


@pytest.fixture(autouse=True)
def _no_real_ollama():
    _hits.clear()
    yield
    if _hits:
        hits = list(_hits)
        _hits.clear()
        pytest.fail(f"test tried to reach a real Ollama server: {hits}; mock it instead", pytrace=False)
