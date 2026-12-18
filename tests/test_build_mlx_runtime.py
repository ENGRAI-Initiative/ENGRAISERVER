from __future__ import annotations

import importlib.util
import shutil
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from engrai_server.runtime import MLX_RUNTIME, RuntimeManagerError, sha256_file, verify_bundle


@pytest.fixture
def builder():
    script = Path(__file__).parents[1] / 'scripts/build-mlx-runtime.py'
    spec = importlib.util.spec_from_file_location('build_mlx_runtime', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def metal_wheel(tmp_path, monkeypatch, builder):
    # The real mlx-metal 0.32.2 wheel owns mlx/lib/mlx.metallib. It is not
    # part of the mlx distribution's file list, despite the shared directory.
    site = tmp_path / 'site-packages'
    shader = site / 'mlx/lib/mlx.metallib'
    shader.parent.mkdir(parents=True)
    shader.write_bytes(b'MTLB\x00test-compiled-shaders')
    package = SimpleNamespace(locate_file=lambda relative: site / relative, files=[])
    monkeypatch.setattr(builder, 'distribution', lambda name: package if name == 'mlx-metal' else None)
    return shader


@pytest.mark.parametrize('locations', [
    ['_internal/libmlx.dylib'],
    ['_internal/mlx/lib/libmlx.dylib'],
    ['_internal/libmlx.dylib', '_internal/mlx/lib/libmlx.dylib'],
])
def test_shaders_follow_every_frozen_dylib_after_relocation(builder, metal_wheel, tmp_path, monkeypatch, locations):
    worker = tmp_path / 'worker'
    for relative in locations:
        dylib = worker / relative
        dylib.parent.mkdir(parents=True, exist_ok=True)
        dylib.write_bytes(b'Mach-O')
    # A stale collected copy must also be replaced by the pinned wheel's data.
    stale = (worker / locations[0]).with_name('mlx.metallib')
    stale.write_bytes(b'old-shaders')
    expected = metal_wheel.read_bytes()
    builder.collect_metal_library(worker)
    relocated = tmp_path / 'moved app with spaces'
    worker.rename(relocated)
    shutil.rmtree(metal_wheel.parents[2])
    elsewhere = tmp_path / 'unrelated cwd'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    for relative in locations:
        shader = (relocated / relative).with_name('mlx.metallib')
        assert shader.is_file() and not shader.is_symlink()
        assert shader.read_bytes() == expected


@pytest.mark.parametrize('failure', ['missing-shader', 'empty-shader', 'missing-dylib'])
def test_missing_metal_assets_fail_before_the_smoke_check(builder, metal_wheel, tmp_path, failure):
    worker = tmp_path / 'worker'
    worker.mkdir()
    if failure != 'missing-dylib':
        (worker / 'libmlx.dylib').write_bytes(b'Mach-O')
    if failure == 'missing-shader':
        metal_wheel.unlink()
    elif failure == 'empty-shader':
        metal_wheel.write_bytes(b'')
    with pytest.raises(RuntimeError, match='compiled shader library|did not collect libmlx.dylib'):
        builder.collect_metal_library(worker)


def test_build_manifests_and_archives_shader_before_smoke_check(builder, metal_wheel, tmp_path, monkeypatch):
    monkeypatch.setattr(builder, 'validate_build_environment', lambda lock: None)
    monkeypatch.setattr('engrai_server.runtime.host_target', lambda: ('macos', 'aarch64'))
    package = builder.distribution('mlx-metal')
    monkeypatch.setattr(builder, 'distribution', lambda name: package)
    monkeypatch.setattr(builder, 'distributions', lambda: [])
    monkeypatch.setattr(builder, 'version', lambda name: '0.32.2')
    stdlib = tmp_path / 'stdlib'
    stdlib.mkdir()
    (stdlib / 'LICENSE.txt').write_text('Python license')
    monkeypatch.setattr(builder.sysconfig, 'get_path', lambda name: str(stdlib))
    smoke_calls = []

    def run(command, **kwargs):
        if 'PyInstaller' in command:
            dist = Path(command[command.index('--distpath') + 1])
            worker = dist / 'engrai-text-worker'
            (worker / '_internal').mkdir(parents=True)
            executable = worker / 'engrai-text-worker'
            executable.write_text('#!/bin/sh\nexit 0\n')
            executable.chmod(0o755)
            # Reproduce a flattened PyInstaller library layout with NO shader.
            (worker / '_internal/libmlx.dylib').write_bytes(b'Mach-O')
        else:
            smoke_calls.append(command)
            bundle = Path(command[0]).parents[1]
            manifest, _ = verify_bundle(bundle)
            shader = 'bin/_internal/mlx.metallib'
            recorded = next(item for item in manifest.files if item.path == shader)
            assert recorded.sha256 == sha256_file(metal_wheel)
            assert command[1:] == ['--help']
            assert list(kwargs['cwd'].iterdir()) == []
            assert kwargs['cwd'] != Path(command[0]).parent
            assert set(kwargs['env']) == {'HOME', 'PATH', 'LANG'}
            assert kwargs['check'] is True
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(builder.subprocess, 'run', run)
    output = tmp_path / 'output'
    monkeypatch.setattr(sys, 'argv', ['build-mlx-runtime.py', '--output-dir', str(output)])
    assert builder.main() == 0
    assert len(smoke_calls) == 1
    archive, = output.glob('*.tar.gz')
    extracted = tmp_path / 'extracted'
    with tarfile.open(archive) as handle:
        handle.extractall(extracted, filter='data')
    manifest, _ = verify_bundle(extracted)
    assert manifest.runtime_id == MLX_RUNTIME
    assert (extracted / 'bin/_internal/mlx.metallib').read_bytes() == metal_wheel.read_bytes()
    assert archive.with_name(archive.name + '.sha256').read_text().startswith(sha256_file(archive))
    (extracted / 'bin/_internal/mlx.metallib').write_bytes(b'damaged')
    with pytest.raises(RuntimeManagerError, match='size mismatch|checksum mismatch'):
        verify_bundle(extracted)
