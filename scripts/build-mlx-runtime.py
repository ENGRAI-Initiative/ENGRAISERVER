#!/usr/bin/env python3
"""Freeze the pinned MLX-LM worker on Apple Silicon; see docs/MLX.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from importlib.metadata import distribution, distributions, version
from pathlib import Path

from engrai_server.runtime import MLX_POLICY, host_target, sha256_file, verify_bundle

ROOT = Path(__file__).resolve().parents[1]


def validate_build_environment(lock: dict) -> None:
    if host_target() != ("macos", "aarch64"):
        raise ValueError("MLX runtime builds require macOS on Apple Silicon")
    if lock["kernel"] != MLX_POLICY.kernel:
        raise ValueError("MLX source lock differs from the runtime policy")
    installed = distribution("mlx-lm")
    origin = json.loads(installed.read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != lock["kernel"]["commit"]:
        raise ValueError("Install mlx-lm from the Git commit in runtime/mlx-lm.lock.json")
    if installed.version != "0.32.2" or version("mlx") != "0.32.2":
        raise ValueError("This recipe requires mlx-lm 0.32.2 and mlx 0.32.2")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist/runtime")
    args = parser.parse_args()
    lock_path = ROOT / "runtime/mlx-lm.lock.json"
    lock = json.loads(lock_path.read_text())
    validate_build_environment(lock)
    with tempfile.TemporaryDirectory(prefix="engrai-mlx-") as temporary:
        work = Path(temporary)
        subprocess.run([
            sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
            "--name", "engrai-text-worker", "--distpath", str(work / "dist"),
            "--workpath", str(work / "work"), "--specpath", str(work),
            "--collect-all", "mlx", "--collect-all", "mlx_lm",
            "--collect-all", "transformers", "--collect-all", "tokenizers",
            "--collect-all", "sentencepiece", "--recursive-copy-metadata", "mlx-lm",
            str(ROOT / "scripts/mlx-entrypoint.py"),
        ], check=True, cwd=ROOT)
        bundle = work / "bundle"
        # Runtime manifests deliberately forbid symlinks. Dereference the
        # frozen app's library links while copying into its final layout.
        shutil.copytree(work / "dist/engrai-text-worker", bundle / "bin", symlinks=False)
        provenance = bundle / "provenance"
        provenance.mkdir()
        shutil.copy2(lock_path, provenance / lock_path.name)
        packages = sorted(f"{item.metadata['Name']}=={item.version}" for item in distributions())
        (provenance / "packages.txt").write_text("\n".join(packages) + "\n")
        licenses = bundle / "licenses"
        licenses.mkdir()
        shutil.copy2(Path(sysconfig.get_path("stdlib")) / "LICENSE.txt", licenses / "Python.txt")
        for name in ("mlx-lm", "mlx", "mlx-metal", "transformers", "tokenizers", "sentencepiece"):
            package = distribution(name)
            for relative in package.files or ():
                if any(part.lower().startswith(("license", "copying", "notice")) for part in relative.parts):
                    source = Path(package.locate_file(relative))
                    if source.is_file():
                        target = licenses / name / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
        manifest = {
            "schema_version": 1, "runtime_id": lock["runtime_id"],
            "runtime_version": lock["runtime_version"], "worker_abi": 1,
            "entrypoint": "bin/engrai-text-worker", "os": "macos", "arch": "aarch64",
            "backend": "mlx", "kernel": lock["kernel"],
            "build": {"options": sorted(MLX_POLICY.required_options),
                      "pyinstaller": version("pyinstaller"), "mlx": version("mlx")},
            "files": [{"path": path.relative_to(bundle).as_posix(),
                       "sha256": sha256_file(path), "size": path.stat().st_size,
                       "mode": path.stat().st_mode & 0o777}
                      for path in sorted(bundle.rglob("*")) if path.is_file()],
        }
        (bundle / "engrai-runtime.json").write_text(json.dumps(manifest, indent=2) + "\n")
        _, executable = verify_bundle(bundle)
        subprocess.run([str(executable), "--help"], check=True, cwd=work, timeout=60)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        archive = args.output_dir / f"{lock['runtime_id']}-{lock['runtime_version']}-macos-aarch64-mlx.tar.gz"
        with tarfile.open(archive, "w:gz") as handle:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    handle.add(path, arcname=path.relative_to(bundle).as_posix())
        with archive.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        archive.with_name(archive.name + ".sha256").write_text(f"{digest}  {archive.name}\n")
        print(archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
