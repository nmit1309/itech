"""Gói demo (4B, mục 4): zip tất định, kiểm sha256 / prompt / model khi giải nén; cache lệch bị bỏ qua."""

from __future__ import annotations

import json
import zipfile

import pytest

from smartcoach import demo_pack as dp


def _tree(root, cache_entry=None):
    b = root / "outputs/dashboard_bundle"
    (b / "traj").mkdir(parents=True)
    (b / "manifest.json").write_text('{"a": 1}', encoding="utf-8")
    (b / "traj" / "x.npy").write_bytes(b"\x00\x01\x02")
    c = root / "outputs/llm/cache"
    c.mkdir(parents=True)
    ident = dp.llm_identity()
    e = cache_entry or {"text": "x", "prompt_sha256": ident["prompt_sha256"], "provider": ident["provider"],
                        "model": ident["model"], "model_digest": ident["model_digest"]}
    (c / "k1.json").write_text(json.dumps(e), encoding="utf-8")
    return root


def test_pack_is_deterministic_and_has_the_manifest(tmp_path):
    root = _tree(tmp_path / "r")
    z1 = dp.pack(out_dir=tmp_path / "o1", root=root)
    z2 = dp.pack(out_dir=tmp_path / "o2", root=root)
    assert z1.read_bytes() == z2.read_bytes()                       # same content -> same bytes
    with zipfile.ZipFile(z1) as z:
        names = z.namelist()
        assert names[0] == dp.MANIFEST and names[1:] == sorted(names[1:])
        assert all(i.date_time == dp.FIXED_TIME for i in z.infolist())
        man = json.loads(z.read(dp.MANIFEST))
    ident = dp.llm_identity()
    assert man["prompt_sha256"] == ident["prompt_sha256"] and man["model_digest"] == ident["model_digest"]
    assert man["contains_human_labels"] is True and "commit" in man
    assert set(man["files"]) == {"outputs/dashboard_bundle/manifest.json", "outputs/dashboard_bundle/traj/x.npy",
                                 "outputs/llm/cache/k1.json"}


def test_pack_refuses_a_cache_entry_of_another_prompt(tmp_path):
    root = _tree(tmp_path / "r", cache_entry={"text": "x", "prompt_sha256": "0" * 64})
    with pytest.raises(dp.PackError, match="lệch"):
        dp.pack(out_dir=tmp_path / "o", root=root)


def test_unpack_round_trip_and_refuses_existing_data_without_overwrite(tmp_path):
    z = dp.pack(out_dir=tmp_path / "o", root=_tree(tmp_path / "r"))
    clone = tmp_path / "clone"
    clone.mkdir()
    man = dp.unpack(z, root=clone)
    assert (clone / "outputs/dashboard_bundle/traj/x.npy").read_bytes() == b"\x00\x01\x02"
    assert len(man["files"]) == 3 and not (clone / "outputs/.demo_unpack_tmp").exists()
    with pytest.raises(dp.PackError, match="--overwrite"):
        dp.unpack(z, root=clone)
    dp.unpack(z, root=clone, overwrite=True)


def _rewrite(src, dst, change):
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w") as zo:
        for n in zi.namelist():
            data = zi.read(n)
            zo.writestr(n, change(n, data))


@pytest.mark.parametrize("change, msg", [
    (lambda n, d: d + b"!" if n.endswith("x.npy") else d, "sha256 lệch"),
    (lambda n, d: json.dumps({**json.loads(d), "prompt_sha256": "f" * 64}).encode() if n == dp.MANIFEST else d,
     "prompt_sha256"),
    (lambda n, d: json.dumps({**json.loads(d), "model_digest": "abc"}).encode() if n == dp.MANIFEST else d,
     "model_digest"),
    (lambda n, d: json.dumps({**json.loads(d), "model": "qwen3:14b"}).encode() if n == dp.MANIFEST else d, "model"),
])
def test_verify_stops_on_any_mismatch_and_writes_nothing(tmp_path, change, msg):
    z = dp.pack(out_dir=tmp_path / "o", root=_tree(tmp_path / "r"))
    bad = tmp_path / "bad.zip"
    _rewrite(z, bad, change)
    clone = tmp_path / "clone"
    clone.mkdir()
    with pytest.raises(dp.PackError, match=msg):
        dp.unpack(bad, root=clone)
    assert not (clone / "outputs").exists()


def test_verify_rejects_paths_outside_the_two_dirs(tmp_path):
    z = dp.pack(out_dir=tmp_path / "o", root=_tree(tmp_path / "r"))
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(z) as zi, zipfile.ZipFile(bad, "w") as zo:
        man = json.loads(zi.read(dp.MANIFEST))
        man["files"]["../evil.txt"] = {"sha256": dp.sha256_bytes(b"x"), "bytes": 1}
        zo.writestr(dp.MANIFEST, json.dumps(man))
        for n in zi.namelist()[1:]:
            zo.writestr(n, zi.read(n))
        zo.writestr("../evil.txt", b"x")
    with pytest.raises(dp.PackError, match="không được phép"):
        dp.verify(bad)


def test_scripts_exit_2_on_mismatch(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    root = Path(dp.__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("unpack_demo", root / "scripts/unpack_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    z = dp.pack(out_dir=tmp_path / "o", root=_tree(tmp_path / "r"))
    bad = tmp_path / "bad.zip"
    _rewrite(z, bad, lambda n, d: d + b"!" if n.endswith("k1.json") else d)
    assert mod.main([str(bad), "--check-only"]) == 2
    assert mod.main([str(z), "--check-only"]) == 0


def test_checkout_is_lf_everywhere_so_hashed_text_inputs_match_on_a_fresh_clone():
    """A fresh Windows clone with core.autocrlf=true wrote CRLF and the bundle refused to load (4B mục 4)."""
    from pathlib import Path
    root = Path(dp.__file__).resolve().parents[2]
    lines = (root / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "* text=auto eol=lf" in lines
