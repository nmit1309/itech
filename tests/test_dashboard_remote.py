"""remote.ensure_bundle: tải bundle riêng tư cho Streamlit Cloud (không gọi mạng; download được thay bằng hàm giả)."""

import hashlib
import io
import zipfile

import pytest

from smartcoach.dashboard import remote


def _zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


def _cfg(url="https://example.invalid/b.zip", sha=None, token="t"):
    vals = {"SMARTCOACH_BUNDLE_URL": url, "SMARTCOACH_BUNDLE_SHA256": sha, "SMARTCOACH_BUNDLE_TOKEN": token}
    return vals.get


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("SMARTCOACH_BUNDLE", raising=False)


def test_downloads_verifies_and_extracts(tmp_path):
    data = _zip({"outputs/dashboard_bundle/manifest.json": "{}", "outputs/llm/cache/a.json": "{}"})
    seen = {}

    def dl(url, token):
        seen["args"] = (url, token)
        return data

    bdir = tmp_path / "outputs" / "dashboard_bundle"
    assert remote.ensure_bundle(bdir, tmp_path, _cfg(sha=hashlib.sha256(data).hexdigest()), dl) is True
    assert (bdir / "manifest.json").exists() and (tmp_path / "outputs/llm/cache/a.json").exists()
    assert seen["args"] == ("https://example.invalid/b.zip", "t")
    # lần sau: đã có bundle, không tải lại
    assert remote.ensure_bundle(bdir, tmp_path, _cfg(sha="x"), lambda *_: pytest.fail("tải lại")) is False


def test_no_url_is_local_noop(tmp_path):
    assert remote.ensure_bundle(tmp_path / "b", tmp_path, _cfg(url=None), lambda *_: pytest.fail("tải")) is False


def test_sha_mismatch_refused(tmp_path):
    data = _zip({"outputs/dashboard_bundle/manifest.json": "{}"})
    with pytest.raises(remote.RemoteBundleError, match="sha256"):
        remote.ensure_bundle(tmp_path / "outputs/dashboard_bundle", tmp_path, _cfg(sha="0" * 64), lambda *_: data)
    assert not (tmp_path / "outputs").exists()


def test_missing_sha_refused(tmp_path):
    with pytest.raises(remote.RemoteBundleError, match="SHA256"):
        remote.ensure_bundle(tmp_path / "b", tmp_path, _cfg(sha=None), lambda *_: b"")


@pytest.mark.parametrize("name", ["outputs/dashboard_bundle/../../evil.py", "app/Home.py", "/abs.txt"])
def test_disallowed_paths_refused(tmp_path, name):
    data = _zip({name: "x"})
    with pytest.raises(remote.RemoteBundleError, match="không được phép"):
        remote.extract(data, hashlib.sha256(data).hexdigest(), tmp_path)
