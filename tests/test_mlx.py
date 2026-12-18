from __future__ import annotations

import importlib.util
import json
import os
import socket
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from engrai_server.domain.deployments import DeploymentProfile
from engrai_server.domain.store import DeploymentStore
from engrai_server.engines.mlx import validate_deployment
from engrai_server.engines.mlx_worker import configure_server
from engrai_server.llamacpp import LlamaCppControlPlane, LlamaCppError
from engrai_server.profiles import ProfileError, ProfileStore
from engrai_server.runtime import (MLX_POLICY, MLX_RUNTIME, TEXT_RUNTIME, IMAGE_RUNTIME,
    MANIFEST_NAME, RuntimeManagerError, verify_bundle, inspect_runtime, install_runtime)
from engrai_server.settings import Settings
from test_runtime import make_bundle
from test_cli_bundle import builder, engine_bundle


def test_builder_requires_apple_silicon_and_pinned_git_provenance(monkeypatch):
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location('build_mlx_runtime', root / 'scripts/build-mlx-runtime.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lock = json.loads((root / 'runtime/mlx-lm.lock.json').read_text())
    monkeypatch.setattr(module, 'host_target', lambda: ('linux', 'aarch64'))
    with pytest.raises(ValueError, match='Apple Silicon'):
        module.validate_build_environment(lock)
    monkeypatch.setattr(module, 'host_target', lambda: ('macos', 'aarch64'))
    package = SimpleNamespace(version='0.32.2', read_text=lambda _: '{}')
    monkeypatch.setattr(module, 'distribution', lambda _: package)
    monkeypatch.setattr(module, 'version', lambda _: '0.32.2')
    with pytest.raises(ValueError, match='Git commit'):
        module.validate_build_environment(lock)
    package.read_text = lambda _: json.dumps({'vcs_info': {'commit_id': MLX_POLICY.kernel['commit']}})
    module.validate_build_environment(lock)


def model_directory(tmp_path):
    model = tmp_path / 'mlx-model'
    model.mkdir()
    for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json'):
        (model / name).write_text('{}')
    (model / 'model.safetensors').write_bytes(b'weights')
    return model


def mlx_bundle(tmp_path):
    bundle = make_bundle(tmp_path)
    path = bundle / MANIFEST_NAME
    manifest = json.loads(path.read_text())
    manifest.update(runtime_id=MLX_RUNTIME, os='macos', arch='aarch64', backend='mlx', kernel=MLX_POLICY.kernel,
                    build={'options': sorted(MLX_POLICY.required_options)})
    path.write_text(json.dumps(manifest))
    return bundle


def test_mlx_profiles_discover_directories_and_detect_missing_shards(tmp_path):
    model = model_directory(tmp_path)
    store = ProfileStore(tmp_path / 'routes', [tmp_path])
    profile = store.save('mlx', name='MLX', model_path=str(model), format='mlx')
    assert profile.routable
    assert store.resolve('mlx').format == 'mlx'
    assert store.discover_models()[0]['path'] == str(model)
    (model / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
        'one': 'model.safetensors', 'two': 'missing.safetensors',
    }}))
    assert not profile.routable
    assert profile.missing_paths == [model / 'missing.safetensors']
    with pytest.raises(ProfileError, match='complete local'):
        store.save('incomplete', name='', model_path=str(model), format='mlx')
    with pytest.raises(ProfileError, match='projectors'):
        (model / 'missing.safetensors').touch()
        store.save('projector', name='', model_path=str(model), format='mlx',
                   mmproj_path=str(tmp_path / 'mmproj.gguf'))


@pytest.mark.parametrize('override', [
    {'compute': {'backend': 'metal'}}, {'compute': {'devices': [0]}},
    {'memory': {'context': 4096}}, {'advanced': {'extra_arguments': ['--port=9000']}},
])
def test_mlx_rejects_incompatible_launch_settings(override):
    deployment = DeploymentProfile(id='mlx', model='mlx', engine='mlx-lm', **override)
    with pytest.raises(ValueError):
        validate_deployment(deployment)


def metal_bundle(tmp_path, *, image=False):
    bundle = engine_bundle(tmp_path, image=image)
    path = bundle / MANIFEST_NAME
    payload = json.loads(path.read_text())
    payload.update(backend='metal', os='macos', arch='aarch64')
    flag = 'SD_METAL' if image else 'GGML_METAL'
    payload['build']['options'] = [option.replace(f'-D{flag}=OFF', f'-D{flag}=ON')
                                   for option in payload['build']['options']]
    path.write_text(json.dumps(payload))
    return bundle


def test_combined_metal_bundle_keeps_all_three_runtimes(tmp_path, monkeypatch):
    monkeypatch.setattr('engrai_server.runtime.host_target', lambda: ('macos', 'aarch64'))
    mlx = mlx_bundle(tmp_path / 'mlx')
    manifest, _ = verify_bundle(mlx)
    lock = json.loads((Path(__file__).parents[1] / 'runtime/mlx-lm.lock.json').read_text())
    assert manifest.kernel == lock['kernel']
    text = metal_bundle(tmp_path / 'text')
    image = metal_bundle(tmp_path / 'image', image=True)
    destination = tmp_path / 'runtimes'
    with pytest.raises(ValueError, match='require --mlx-runtime'):
        builder.embed_runtimes(destination, text, image)
    assert builder.embed_runtimes(destination, text, image, mlx) == 'metal'
    statuses = [inspect_runtime(destination, key) for key in (TEXT_RUNTIME, IMAGE_RUNTIME, MLX_RUNTIME)]
    assert all(status['verified'] for status in statuses)
    assert [status['backend'] for status in statuses] == ['metal', 'metal', 'mlx']
    assert len({status['path'] for status in statuses}) == 3
    # Reinstalling MLX must never replace the GGUF active pointer.
    install_runtime(mlx, destination)
    assert inspect_runtime(destination)['path'] == statuses[0]['path']
    with pytest.raises(ValueError, match='text runtime and an image runtime'):
        builder.embed_runtimes(tmp_path / 'wrong', mlx, image)
    Path(statuses[2]['executable']).write_text('damaged')
    assert not inspect_runtime(destination, MLX_RUNTIME)['verified']
    assert inspect_runtime(destination, TEXT_RUNTIME)['verified']
    assert inspect_runtime(destination, IMAGE_RUNTIME)['verified']


def test_mlx_runtime_enforces_platform_identity_and_source(tmp_path):
    bundle = mlx_bundle(tmp_path)
    path = bundle / MANIFEST_NAME
    original = json.loads(path.read_text())
    for update, message in [({'arch': 'x86_64'}, 'Apple Silicon'),
                            ({'runtime_id': TEXT_RUNTIME}, 'exclusively'),
                            ({'backend': 'metal'}, 'exclusively'),
                            ({'kernel': {**MLX_POLICY.kernel, 'commit': '0' * 40}}, 'provenance')]:
        path.write_text(json.dumps({**original, **update}))
        with pytest.raises(RuntimeManagerError, match=message):
            verify_bundle(bundle, require_host=False)


def test_combined_runtimes_survive_frozen_relocation(tmp_path, monkeypatch):
    monkeypatch.setattr('engrai_server.runtime.host_target', lambda: ('macos', 'aarch64'))
    original = tmp_path / 'original'
    install_runtime(metal_bundle(tmp_path / 'text'), original / 'runtimes')
    install_runtime(mlx_bundle(tmp_path / 'mlx'), original / 'runtimes')
    relocated = tmp_path / 'relocated app'
    original.rename(relocated)
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'executable', str(relocated / 'engrai-server'))
    monkeypatch.setenv('ENGRAI_HOME', str(tmp_path / 'user'))
    for runtime_id, backend in ((TEXT_RUNTIME, 'metal'), (MLX_RUNTIME, 'mlx')):
        status = inspect_runtime(tmp_path / 'user/runtimes', runtime_id)
        assert status['verified'] and status['backend'] == backend
        assert Path(status['executable']).is_relative_to(relocated)
    assert not (tmp_path / 'user').exists()


def test_worker_restricts_model_selection_and_waits_for_weights(tmp_path):
    class Provider:
        def __init__(self, args):
            self.model = None
        def load(self, *args):
            return args
    class Generator:
        @property
        def is_healthy(self):
            return True
    server = SimpleNamespace(ModelProvider=Provider, ResponseGenerator=Generator)
    configure_server(server, 'my-route')
    provider = server.ModelProvider(SimpleNamespace(model=str(tmp_path)))
    assert provider.load('my-route') == ('default_model', None, 'default_model')
    with pytest.raises(ValueError, match='not assigned'):
        provider.load('external/model')
    with pytest.raises(ValueError, match='Adapters'):
        provider.load('my-route', '/tmp/adapter')
    generator = server.ResponseGenerator()
    generator.model_provider = provider
    assert not generator.is_healthy
    provider.model = object()
    assert generator.is_healthy


@pytest.fixture
async def mlx_control(tmp_path):
    profiles = ProfileStore(tmp_path / 'routes', [])
    profile = profiles.save('mlx', name='MLX', model_path=str(model_directory(tmp_path)),
                            format='mlx', prompt={'template': 'metadata', 'thinking': False})
    deployments = DeploymentStore(tmp_path / 'deployments')
    deployments.save(DeploymentProfile(id='mlx', model='mlx', engine='mlx-lm'))
    control = LlamaCppControlPlane(Settings(model_state_path=tmp_path / 'state.json'), profiles, deployments)
    yield control, profile
    await control.client.aclose()


async def test_mlx_compile_skips_llama_device_probe(mlx_control, monkeypatch, tmp_path):
    control, profile = mlx_control
    monkeypatch.setattr(control, '_runtime_status', lambda runtime_id: {
        'backend': 'mlx', 'version': 'test', 'path': str(tmp_path), 'executable': '/worker',
    })
    probe = Mock(side_effect=AssertionError('MLX cannot list llama.cpp devices'))
    monkeypatch.setattr('engrai_server.llamacpp.probe_devices', probe)
    planned, launch = await control.compile(profile)
    assert planned.compute.backend == 'mlx'
    assert '--model' in launch.arguments and '--ctx-size' not in launch.arguments
    assert launch.environment['ENGRAI_MLX_ROUTE'] == 'mlx'
    assert launch.environment['HF_HUB_OFFLINE'] == '1'
    probe.assert_not_called()
    monkeypatch.setattr(control, '_components', AsyncMock(return_value=(
        {'backend': 'metal', 'version': 'test'}, Path('/worker'), (),
    )))
    with pytest.raises(LlamaCppError, match='requires the MLX'):
        await control.compile(profile)


async def test_switching_formats_uses_both_runtimes_and_preserves_embeddings(mlx_control, tmp_path, monkeypatch):
    from engrai_server.engines.llamacpp import LlamaCppDevice
    from engrai_server.ledger.embedder import EmbeddingWorker

    control, mlx = mlx_control
    monkeypatch.setattr('engrai_server.runtime.host_target', lambda: ('macos', 'aarch64'))
    root = tmp_path / 'runtimes'
    control.settings.runtime_dir = root
    text_status = install_runtime(metal_bundle(tmp_path / 'text'), root)
    mlx_status = install_runtime(mlx_bundle(tmp_path / 'runtime-mlx'), root)
    weights = tmp_path / 'model.gguf'
    weights.write_bytes(b'GGUF')
    gguf = control.profiles.save('gguf', name='GGUF', model_path=str(weights))
    control.deployments.save(DeploymentProfile(id='gguf', model='gguf', engine='llama.cpp',
                                              memory={'context': 2048}))
    monkeypatch.setattr('engrai_server.llamacpp.probe_devices', Mock(return_value=(
        LlamaCppDevice('MTL0', 'metal', 0, 'Apple', 16384, 8000),
    )))
    events = []
    async def stop():
        events.append(('stop', control.worker.provider))
        control.worker.process = None
    async def start(route, launch):
        assert control.worker.process is None
        assert control.generation_lock.locked()
        events.append(('start', control.worker.provider))
        expected = mlx_status if route == 'mlx' else text_status
        assert str(launch.executable) == expected['executable']
        control.worker.process = SimpleNamespace(pid=len(events), returncode=None)
    monkeypatch.setattr(control.worker, 'start', start)
    monkeypatch.setattr(control.worker, 'stop', stop)
    monkeypatch.setattr(control.worker, 'status', AsyncMock(return_value={'owned': True, 'ready': True}))
    monkeypatch.setattr(control.worker, 'launch_log', lambda: '')
    for profile, backend in ((gguf, 'metal'), (mlx, 'mlx'), (gguf, 'metal')):
        assert await control.load(profile)
        assert (await control.engine_status())['backend'] == backend
        assert (await control.snapshot())['paths']['executable'] == (
            mlx_status if backend == 'mlx' else text_status)['executable']
        assert not await control.load(profile)  # The active worker is reused.
    assert events == [('start', 'llama.cpp'), ('stop', 'llama.cpp'),
                      ('start', 'mlx-lm'), ('stop', 'mlx-lm'), ('start', 'llama.cpp')]
    embedder = EmbeddingWorker(control.settings)
    try:
        assert str(embedder._executable()) == text_status['executable']
    finally:
        await embedder.worker.client.aclose()
    await control.unload()
    assert control.worker.process is None


async def test_missing_mlx_does_not_repurpose_the_gguf_runtime(mlx_control, tmp_path, monkeypatch):
    control, mlx = mlx_control
    monkeypatch.setattr('engrai_server.runtime.host_target', lambda: ('macos', 'aarch64'))
    control.settings.runtime_dir = tmp_path / 'runtimes'
    install_runtime(metal_bundle(tmp_path / 'text'), control.settings.runtime_dir)
    with pytest.raises(LlamaCppError, match='MLX runtime is not installed'):
        await control.compile(mlx)
    assert inspect_runtime(control.settings.runtime_dir)['verified']


@pytest.mark.parametrize('streaming', [False, True])
async def test_mlx_forwards_native_chat_and_releases_lock(mlx_control, monkeypatch, streaming):
    control, profile = mlx_control
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[]}\n\ndata: [DONE]\n\n' if streaming else b'{"choices":[]}'
    def handle(request):
        assert request.url.path == '/v1/chat/completions'
        assert json.loads(request.content)['model'] == profile.id
        return httpx.Response(200, stream=Body())
    await control.client.aclose()
    control.client = httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url='http://worker')
    monkeypatch.setattr(control, 'ensure_model', AsyncMock(return_value=True))
    template = AsyncMock(side_effect=AssertionError('MLX has no /props endpoint'))
    monkeypatch.setattr(control, '_chat_template', template)
    _, chunks = await control.forward_openai('POST', 'chat/completions', json.dumps({
        'model': profile.id, 'messages': [{'role': 'user', 'content': 'Hello'}], 'stream': streaming,
    }).encode(), '', 'application/json')
    body = b''.join([part async for part in chunks])
    assert b'choices' in body
    assert not control.generation_lock.locked()
    template.assert_not_awaited()


@pytest.mark.skipif(not os.environ.get('ENGRAI_TEST_MLX_BUNDLE'), reason='requires a frozen MLX bundle on Apple Silicon')
async def test_real_mlx_bundle(tmp_path):
    """Exercise frozen imports, Metal kernels, local loading and OpenAI streaming."""
    from huggingface_hub import hf_hub_download, snapshot_download
    archive = Path(os.environ['ENGRAI_TEST_MLX_BUNDLE']).resolve()
    model = snapshot_download('mlx-community/Qwen3-0.6B-4bit',
        revision='73e3e38d981303bc594367cd910ea6eb48349da8',
        cache_dir=str(tmp_path / 'models'), allow_patterns=['*.json', '*.safetensors', '*.model'])
    gguf_model = hf_hub_download('unsloth/Qwen3-0.6B-GGUF', 'Qwen3-0.6B-Q4_K_M.gguf',
        revision='50968a4468ef4233ed78cd7c3de230dd1d61a56b', cache_dir=str(tmp_path / 'models'))
    relocated = tmp_path / 'relocated app'
    relocated.mkdir()
    with tarfile.open(archive) as handle:
        handle.extractall(relocated, filter='data')
    runtime_dir = relocated / 'engrai-server/runtimes'
    profiles = ProfileStore(tmp_path / 'routes', [])
    profiles.save('smoke', name='Smoke', model_path=model, format='mlx')
    profiles.save('gguf', name='GGUF', model_path=gguf_model)
    deployments = DeploymentStore(tmp_path / 'deployments')
    deployments.save(DeploymentProfile(id='smoke', model='smoke', engine='mlx-lm'))
    deployments.save(DeploymentProfile(id='gguf', model='gguf', engine='llama.cpp',
                                      memory={'context': 2048}))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    control = LlamaCppControlPlane(Settings(
        runtime_dir=runtime_dir, model_state_path=tmp_path / 'state.json',
        text_engine_port=port, text_engine_log_path=tmp_path / 'worker.log',
    ), profiles, deployments)
    try:
        for model_id, stream in (('gguf', False), ('smoke', False), ('smoke', True), ('gguf', True)):
            response, chunks = await control.forward_openai('POST', 'chat/completions', json.dumps({
                'model': model_id, 'messages': [{'role': 'user', 'content': 'Say hello.'}],
                'max_tokens': 16, 'stream': stream,
            }).encode(), '', 'application/json')
            body = b''.join([chunk async for chunk in chunks])
            assert response.status_code == 200, body
            assert b'[DONE]' in body if stream else json.loads(body)['choices']
        await control.unload()
        assert control.worker.process is None
    finally:
        await control.close()
