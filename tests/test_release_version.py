from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_version", ROOT / "scripts/check-version.py")
assert spec and spec.loader
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


@pytest.fixture
def release_tree(tmp_path):
    for name in ("scripts/release.sh", "pyproject.toml", "uv.lock", "ui/package.json", "ui/package-lock.json", "Containerfile", ".copr/engrai-server.spec"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path


def test_release_versions_agree():
    assert checker.check_version() == checker.release_version()


def set_version(root, version):
    path = root / "scripts/release.sh"
    path.write_text(path.read_text().replace(f"VERSION={checker.release_version(root)}", f"VERSION={version}"))


def test_changing_version_updates_only_its_copies(release_tree):
    before = {p: p.read_text().splitlines() for p in release_tree.rglob("*") if p.is_file()}
    set_version(release_tree, "98.7.6")
    with pytest.raises(ValueError, match="Version mismatch"):
        checker.check_version(release_tree)
    assert checker.check_version(release_tree, write=True) == "98.7.6"
    assert checker.check_version(release_tree) == "98.7.6"
    changed = {}
    for path, lines in before.items():
        after = path.read_text().splitlines()
        assert len(after) == len(lines)
        changed[path.name] = sum(a != b for a, b in zip(lines, after))
    assert changed == {
        "release.sh": 1, "pyproject.toml": 1, "uv.lock": 1,
        "package.json": 1, "package-lock.json": 2, "Containerfile": 1,
        "engrai-server.spec": 1,
    }


@pytest.mark.parametrize("version", ["", "1.2", "v1.2.3", "1.2.3-beta", "01.2.3"])
def test_invalid_version_is_rejected(release_tree, version):
    set_version(release_tree, version)
    with pytest.raises(ValueError, match="VERSION must look like"):
        checker.check_version(release_tree, write=True)


@pytest.mark.parametrize("name", ["pyproject.toml", "uv.lock", "ui/package.json", "ui/package-lock.json", "Containerfile", ".copr/engrai-server.spec"])
def test_stale_release_metadata_is_rejected(release_tree, name):
    current = checker.check_version(release_tree)
    path = release_tree / name
    path.write_text(path.read_text().replace(current, "99.0.0"))
    with pytest.raises(ValueError, match="Version mismatch"):
        checker.check_version(release_tree)


def test_nested_npm_lock_version_is_checked(release_tree):
    path = release_tree / "ui/package-lock.json"
    lock = json.loads(path.read_text())
    lock["packages"][""]["version"] = "99.0.0"
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="root package"):
        checker.check_version(release_tree)


def test_gateway_and_cli_report_package_version():
    from engrai_server.cli import version
    from engrai_server.main import app

    assert app.version == version() == checker.check_version()
