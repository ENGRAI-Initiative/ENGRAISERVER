from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest


@pytest.fixture
def model_pull_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CONTROL_API_KEYS", "pull-api-key")
    monkeypatch.setenv("CONTROL_ADMIN_TOKEN", "a-long-enough-password")
    monkeypatch.setenv("CREDENTIALS_PATH", str(tmp_path / "credentials.json"))
    monkeypatch.setenv("PREFERENCES_PATH", str(tmp_path / "preferences.json"))
    monkeypatch.setenv("ENGRAI_ROUTE_DIR", str(tmp_path / "routes"))
    monkeypatch.setenv("ENGRAI_TEXT_ENGINE_LOG", str(tmp_path / "text.log"))
    monkeypatch.setenv("MODEL_STATE_PATH", str(tmp_path / "runtime.json"))
    monkeypatch.setenv("ENGRAI_MODEL_DOWNLOAD_DIR", str(tmp_path / "hub"))
    monkeypatch.setenv(
        "ENGRAI_MODEL_DOWNLOAD_STATE_PATH", str(tmp_path / "downloads.json")
    )
    monkeypatch.setenv("ENGRAI_TEXT_ENGINE_PORT", "5928")

    from engrai_server.settings import get_settings

    get_settings.cache_clear()
    import engrai_server.main

    module = importlib.reload(engrai_server.main)
    module.model_downloads._snapshot_fn = lambda **_kwargs: [
        SimpleNamespace(
            commit_hash="b" * 40,
            file_size=1024,
            filename="model-Q4_K_M.gguf",
            is_cached=False,
            will_download=True,
        )
    ]
    module.pull_test_session, _ = module.credentials.create_session()
    yield module
    get_settings.cache_clear()


@pytest.fixture
async def model_pull_api(model_pull_module):
    transport = httpx.ASGITransport(app=model_pull_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        yield client, model_pull_module


@pytest.mark.asyncio
async def test_model_pull_preview_is_admin_only(model_pull_api) -> None:
    client, _ = model_pull_api
    response = await client.post(
        "/control/model-pulls/preview",
        json={"repo_id": "owner/repo", "allow_patterns": ["*.gguf"]},
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_model_pull_preview_returns_pinned_file_set(model_pull_api) -> None:
    client, module = model_pull_api
    response = await client.post(
        "/control/model-pulls/preview",
        headers={"Authorization": f"Bearer {module.pull_test_session}"},
        json={"repo_id": "owner/repo", "allow_patterns": ["*.gguf"]},
    )
    assert response.status_code == 200
    assert response.json()["commit_hash"] == "b" * 40
    assert response.json()["files"][0]["filename"] == "model-Q4_K_M.gguf"


@pytest.mark.asyncio
async def test_model_pull_api_rejects_path_like_revision(model_pull_api) -> None:
    client, module = model_pull_api
    response = await client.post(
        "/control/model-pulls/preview",
        headers={"Authorization": f"Bearer {module.pull_test_session}"},
        json={
            "repo_id": "owner/repo",
            "revision": "../../etc/passwd",
            "allow_patterns": ["*.gguf"],
        },
    )
    assert response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["search?q=llama", "variants?repo=owner/repo"])
async def test_model_browser_is_admin_only(model_pull_api, path):
    client, _ = model_pull_api
    assert (await client.get("/control/model-browser/" + path)).status_code == 401


@pytest.mark.asyncio
async def test_model_browser_routes_and_safe_errors(model_pull_api, monkeypatch):
    client, module = model_pull_api
    headers = {"Authorization": f"Bearer {module.pull_test_session}"}
    monkeypatch.setattr(module.model_browser, "search", lambda q, **_: {"models": [{"repo_id": q}]})
    result = await client.get("/control/model-browser/search?q=llama", headers=headers)
    assert result.json() == {"models": [{"repo_id": "llama"}]}
    assert (await client.get("/control/model-browser/search?q=", headers=headers)).status_code == 422
    def unavailable(_, **kwargs):
        raise RuntimeError("private transport detail")
    monkeypatch.setattr(module.model_browser, "variants", unavailable)
    result = await client.get("/control/model-browser/variants?repo=owner/repo", headers=headers)
    assert result.status_code == 502
    assert "private transport detail" not in result.text


async def test_mlx_profile_api_persists_format_and_engine(model_pull_api, tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from test_mlx import model_directory

    client, module = model_pull_api
    monkeypatch.setattr(module, "gateway_snapshot", AsyncMock(return_value={}))
    headers = {"Authorization": f"Bearer {module.pull_test_session}"}
    body = {"model_path": str(model_directory(tmp_path)), "format": "mlx",
            "deployment": {"compute": {"backend": "mlx"}}}
    result = await client.put("/control/profiles/mlx", headers=headers, json=body)
    assert result.status_code == 200, result.text
    saved = (await client.get("/control/profiles/mlx", headers=headers)).json()['profile']
    assert saved['format'] == 'mlx'
    assert saved['deployment']['engine'] == 'mlx-lm'
    assert saved['routable']
    body['deployment']['advanced'] = {'extra_arguments': ['--host=0.0.0.0']}
    rejected = await client.put("/control/profiles/mlx", headers=headers, json=body)
    assert rejected.status_code == 400
    assert module.deployments.get('mlx').advanced.extra_arguments == []
    body['format'] = 'gguf'
    assert (await client.put("/control/profiles/mlx", headers=headers, json=body)).status_code == 400


@pytest.mark.parametrize("endpoint,query", [("search", "q=demo"), ("variants", "repo=owner/demo")])
async def test_model_browser_routes_formats_and_rejects_unknowns(model_pull_api, monkeypatch, endpoint, query):
    client, module = model_pull_api
    headers = {"Authorization": f"Bearer {module.pull_test_session}"}
    calls = []
    def browse(value, *, format):
        calls.append((value, format))
        return {"format": format}
    monkeypatch.setattr(module.model_browser, endpoint, browse)
    response = await client.get(f"/control/model-browser/{endpoint}?{query}&format=mlx", headers=headers)
    assert response.status_code == 200 and response.json()["format"] == "mlx"
    assert calls[-1][1] == "mlx"
    response = await client.get(f"/control/model-browser/{endpoint}?{query}", headers=headers)
    assert response.status_code == 200 and calls[-1][1] == "gguf"
    response = await client.get(f"/control/model-browser/{endpoint}?{query}&format=invalid", headers=headers)
    assert response.status_code == 422
    assert len(calls) == 2


async def test_mlx_hub_install_downloads_complete_snapshot_and_creates_routable_profile(model_pull_api, monkeypatch):
    from unittest.mock import AsyncMock
    from engrai_server.model_browser import ModelBrowser

    client, module = model_pull_api
    headers = {"Authorization": f"Bearer {module.pull_test_session}"}
    commit = "c" * 40
    names = ["config.json", "tokenizer_config.json", "tokenizer.json",
             "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
             "model.safetensors.index.json", "chat_template.jinja"]
    index = '{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}'
    snapshot = module.model_downloads.cache_dir / "models--owner--demo-4bit" / "snapshots" / commit
    calls = []
    def download(**kwargs):
        assert kwargs["revision"] == commit
        path = snapshot / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(index if path.name == "model.safetensors.index.json" else "{}")
        calls.append(path.name)
        return str(path)
    def resolve(**kwargs):
        assert kwargs["revision"] == commit
        assert set(kwargs["allow_patterns"]) == set(names)
        return [SimpleNamespace(commit_hash=commit, file_size=2, filename=name,
                                is_cached=False, will_download=True) for name in names]
    hub = SimpleNamespace(model_info=lambda *a, **kw: SimpleNamespace(
        sha=commit, siblings=[SimpleNamespace(rfilename=name, size=2) for name in names]))
    monkeypatch.setattr(module, "model_browser", ModelBrowser(hub, download))
    monkeypatch.setattr(module.model_downloads, "_snapshot_fn", resolve)
    monkeypatch.setattr(module.model_downloads, "_file_fn", download)
    monkeypatch.setattr(module, "gateway_snapshot", AsyncMock(return_value={}))
    response = await client.get("/control/model-browser/variants?repo=owner/demo-4bit&format=mlx", headers=headers)
    assert response.status_code == 200, response.text
    catalog = response.json()
    body = {"repo_id": catalog["repo_id"], "revision": catalog["commit_hash"],
            "filenames": catalog["variants"][0]["files"]}
    preview = await client.post("/control/model-pulls/preview", headers=headers, json=body)
    assert preview.status_code == 200 and preview.json()["files_total"] == len(names)
    response = await client.post("/control/model-pulls", headers=headers, json=body)
    assert response.status_code == 202, response.text
    task_id = response.json()["task"]["id"]
    await module.model_downloads._runners[task_id]
    status = (await client.get("/control/model-pulls", headers=headers)).json()
    task = next(task for task in status["tasks"] if task["id"] == task_id)
    assert task["status"] == "completed", task
    assert task["snapshot_path"] == str(snapshot)
    assert set(calls) == set(names)
    assert any(item["path"] == str(snapshot) and item["format"] == "mlx"
               for item in module.profiles.discover_models())
    saved = await client.put("/control/profiles/downloaded-mlx", headers=headers, json={
        "model_path": task["snapshot_path"], "format": "mlx",
        "prompt": {"template": "metadata"},
        "deployment": {"engine": "mlx-lm", "compute": {"backend": "mlx"}},
    })
    assert saved.status_code == 200, saved.text
    assert saved.json()["profile"]["routable"]
    assert saved.json()["profile"]["format"] == "mlx"
