"""Tests for scripts/protected_paths_manifest.py, run against a temp tree only."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "protected_paths_manifest.py"


def run(root, *args):
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root), *args],
                          capture_output=True, text=True)


def make_tree(root):
    (root / "data" / "sub").mkdir(parents=True)
    (root / "data" / "a.bin").write_bytes(b"alpha" * 100)
    (root / "data" / "sub" / "b.bin").write_bytes(b"beta")
    (root / "logs").mkdir()
    (root / "logs" / "run.txt").write_text("log line\n")
    return ["data", "logs/run.txt"]


def write_manifest(root, paths):
    manifest = root / "manifest.txt"
    r = run(root, "--write", str(manifest), "--paths", *paths)
    assert r.returncode == 0, r.stderr
    return manifest


def test_write_then_verify_is_clean(tmp_path):
    paths = make_tree(tmp_path)
    m = write_manifest(tmp_path, paths)
    text = m.read_text()
    assert "data/a.bin" in text and "logs/run.txt" in text and "500" in text
    r = run(tmp_path, "--verify", str(m))
    assert r.returncode == 0, r.stdout + r.stderr


def test_modified_file_is_detected(tmp_path):
    paths = make_tree(tmp_path)
    m = write_manifest(tmp_path, paths)
    with open(tmp_path / "data" / "sub" / "b.bin", "ab") as f:
        f.write(b"x")
    r = run(tmp_path, "--verify", str(m))
    assert r.returncode == 1
    assert "MODIFIED data/sub/b.bin" in r.stdout
    assert "data/a.bin" not in r.stdout


def test_same_size_modification_is_detected(tmp_path):
    paths = make_tree(tmp_path)
    m = write_manifest(tmp_path, paths)
    (tmp_path / "logs" / "run.txt").write_text("LOG line\n")
    r = run(tmp_path, "--verify", str(m))
    assert r.returncode == 1
    assert "MODIFIED logs/run.txt" in r.stdout


def test_new_file_in_protected_dir_is_detected(tmp_path):
    paths = make_tree(tmp_path)
    m = write_manifest(tmp_path, paths)
    (tmp_path / "data" / "new.bin").write_bytes(b"new")
    r = run(tmp_path, "--verify", str(m))
    assert r.returncode == 1
    assert "ADDED data/new.bin" in r.stdout


def test_deleted_file_is_detected(tmp_path):
    paths = make_tree(tmp_path)
    m = write_manifest(tmp_path, paths)
    (tmp_path / "data" / "a.bin").unlink()
    r = run(tmp_path, "--verify", str(m))
    assert r.returncode == 1
    assert "DELETED data/a.bin" in r.stdout


def test_missing_path_is_reported_not_crashed(tmp_path):
    paths = make_tree(tmp_path) + ["nope/absent"]
    r = run(tmp_path, "--write", str(tmp_path / "m.txt"), "--paths", *paths)
    assert r.returncode == 0
    assert "Traceback" not in r.stderr
    assert "nope/absent" in r.stdout + r.stderr
    assert "MISSING" in (tmp_path / "m.txt").read_text()
    # still missing at verify: not drift, but reported
    v = run(tmp_path, "--verify", str(tmp_path / "m.txt"))
    assert v.returncode == 0
    assert "Traceback" not in v.stderr
    # a path that existed at write time and vanished is drift
    (tmp_path / "logs" / "run.txt").unlink()
    (tmp_path / "logs").rmdir()
    v = run(tmp_path, "--verify", str(tmp_path / "m.txt"))
    assert v.returncode == 1
    assert "DELETED logs/run.txt" in v.stdout
    assert "ADDED" not in v.stdout
    assert "1 file(s) changed" in v.stdout


def load_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ppm", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_blake2b_fallback_recorded_and_honoured(tmp_path, monkeypatch, capsys):
    paths = make_tree(tmp_path)
    mod = load_module()
    monkeypatch.setattr(mod, "default_algo", lambda: "blake2b")
    m = tmp_path / "m.txt"
    assert mod.main(["--root", str(tmp_path), "--write", str(m), "--paths", *paths]) == 0
    assert "# algo=blake2b" in m.read_text()
    # verify must use the recorded algo, not re-detect
    monkeypatch.setattr(mod, "default_algo", lambda: "xxh3_128")
    assert mod.main(["--root", str(tmp_path), "--verify", str(m)]) == 0
    (tmp_path / "data" / "a.bin").write_bytes(b"changed")
    assert mod.main(["--root", str(tmp_path), "--verify", str(m)]) == 1


def test_missing_digest_library_exits_2_not_1(tmp_path, monkeypatch):
    paths = make_tree(tmp_path)
    m = write_manifest(tmp_path, paths)
    assert "# algo=xxh3_128" in m.read_text()
    mod = load_module()
    monkeypatch.setitem(sys.modules, "xxhash", None)
    assert mod.main(["--root", str(tmp_path), "--verify", str(m)]) == 2


def test_missing_manifest_exits_2(tmp_path):
    assert run(tmp_path, "--verify", str(tmp_path / "nope.txt")).returncode == 2


def test_corrupt_manifest_exits_2_naming_line(tmp_path):
    paths = make_tree(tmp_path)
    m = write_manifest(tmp_path, paths)
    with open(m, "a") as f:
        f.write("truncated-line-no-tabs\n")
    r = run(tmp_path, "--verify", str(m))
    assert r.returncode == 2
    assert "line" in r.stderr and "Traceback" not in r.stderr
    m.write_text("data/a.bin\t5\tabc\n")  # no algo header
    assert run(tmp_path, "--verify", str(m)).returncode == 2


def test_tab_in_filename_refused(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "bad\tname").write_text("x")
    r = run(tmp_path, "--write", str(tmp_path / "m.txt"), "--paths", "d")
    assert r.returncode == 2


def test_symlinked_directory_is_refused_loudly(tmp_path):
    paths = make_tree(tmp_path)
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "f").write_text("x")
    (tmp_path / "data" / "lnk").symlink_to(tmp_path / "real")
    r = run(tmp_path, "--write", str(tmp_path / "m.txt"), "--paths", *paths)
    assert r.returncode == 2 and "symlink" in r.stderr
    (tmp_path / "top").symlink_to(tmp_path / "real")
    r = run(tmp_path, "--write", str(tmp_path / "m.txt"), "--paths", "top")
    assert r.returncode == 2 and "symlink" in r.stderr


def test_symlinked_file_size_matches_target(tmp_path):
    paths = make_tree(tmp_path)
    (tmp_path / "data" / "lnk").symlink_to(tmp_path / "data" / "a.bin")
    m = write_manifest(tmp_path, paths)
    assert "data/lnk\t500\t" in m.read_text()
