from __future__ import annotations

import io
import json

import httpx
import pytest

from engrai_server import quickrun
from engrai_server.cli import build_parser, main
from engrai_server.quickrun import choose_variant, parse_reference, profile_id, pull_model, run_model
from engrai_server.terminal import ClientError

REPO = "owner/Demo-GGUF"
SNAPSHOT = "/hub/models--owner--Demo-GGUF/snapshots/" + "a" * 40


def variant(name, quant, **extra):
    return {"id": name, "quantization": quant, "files": [name], "complete": True, "bytes_total": 1, **extra}


VARIANTS = [variant("demo-Q4_K_M.gguf", "Q4_K_M"), variant("demo-Q8_0.gguf", "Q8_0")]


@pytest.mark.parametrize("value,expected", [
    ("owner/repo", ("owner/repo", None)),
    ("owner/repo:Q4_K_M", ("owner/repo", "Q4_K_M")),
    ("hf.co/owner/repo:Q8_0", ("owner/repo", "Q8_0")),
    ("https://huggingface.co/owner/re.po-1/", ("owner/re.po-1", None)),
    ("owner/repo:sub/model.gguf", ("owner/repo", "sub/model.gguf")),
])
def test_references(value, expected):
    assert parse_reference(value) == expected


@pytest.mark.parametrize("value", ["owner/", "/repo", "owner/repo:", "a b/c", "https://example.com/a/b"])
def test_invalid_references(value):
    with pytest.raises(ClientError):
        parse_reference(value)


def test_variant_choice():
    assert choose_variant(VARIANTS, None)["quantization"] == "Q4_K_M"
    assert choose_variant(VARIANTS, "q8_0")["quantization"] == "Q8_0"
    assert choose_variant(VARIANTS, "demo-Q8_0.gguf")["quantization"] == "Q8_0"
    unsloth = [variant("d-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"), variant("mtp-d-Q4_K_XL.gguf", "Q4_K_XL")]
    assert choose_variant(unsloth, "Q4_K_XL")["id"] == "d-UD-Q4_K_XL.gguf"
    assert choose_variant([variant("only.gguf", "Unspecified")], None)["id"] == "only.gguf"


@pytest.mark.parametrize("variants,tag,message", [
    (VARIANTS, "Q2_K", "No complete variant"),
    ([variant("a-Q4_0.gguf", "Q4_0"), variant("b-Q4_0.gguf", "Q4_0")], "Q4_0", "more than one"),
    ([variant("a-Q2_K.gguf", "Q2_K"), variant("a-Q3_K.gguf", "Q3_K")], None, "explicit variant"),
    ([variant("a-Q4_K_M.gguf", "Q4_K_M", complete=False)], "Q4_K_M", "No complete variant"),
])
def test_variant_choice_never_guesses(variants, tag, message):
    with pytest.raises(ClientError, match=message):
        choose_variant(variants, tag)


def test_profile_ids_are_valid():
    assert profile_id(REPO, VARIANTS[0]) == "Demo-Q4_K_M"
    assert profile_id("o/Demo", variant("x/a b.gguf", "Unspecified")) == "Demo-a-b"


class Gateway:
    def __init__(self, profile=None, outcome="completed", variants=None):
        self.profile, self.outcome = profile, outcome
        self.variants = variants if variants is not None else VARIANTS
        self.requested_format = None
        self.calls, self.saved, self.pull, self.chat = [], None, None, None

    def __call__(self, request):
        path, method = request.url.path, request.method
        if path == "/healthz":
            return httpx.Response(200, json={"ok": True})
        self.calls.append((method, path))
        body = json.loads(request.content) if request.content else None
        if path == "/control/model-browser/variants":
            self.requested_format = request.url.params.get("format")
            return httpx.Response(200, json={"repo_id": REPO, "commit_hash": "a" * 40, "variants": self.variants})
        if path.startswith("/control/profiles/"):
            if method == "PUT":
                self.saved = body
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(200, json={"profile": self.profile}) if self.profile else httpx.Response(404, json={})
        task = {"id": "t", "status": "queued", "bytes_total": 0, "bytes_completed": 0}
        if path == "/control/model-pulls" and method == "POST":
            self.pull = body
            return httpx.Response(202, json={"task": task})
        if path == "/control/model-pulls":
            return httpx.Response(200, json={"tasks": [
                {**task, "status": self.outcome, "snapshot_path": SNAPSHOT, "error": "disk full"}]})
        if path == "/v1/chat/completions":
            self.chat = body
            return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
        assert path.endswith("/load"), path
        return httpx.Response(200, json={"ok": True})


def run(gateway, monkeypatch, *argv):
    monkeypatch.setattr(quickrun, "POLL_SECONDS", 0)
    monkeypatch.setattr("sys.stdin", io.StringIO("hello"))
    args = build_parser().parse_args(["run", *argv, "--no-stream"])
    args.admin_token = args.api_key = "token"
    with httpx.Client(base_url="http://gateway/", transport=httpx.MockTransport(gateway)) as client:
        return run_model(client, args)


def test_first_run_pulls_saves_loads_and_chats(monkeypatch, capsys):
    gateway = Gateway()
    assert run(gateway, monkeypatch, f"{REPO}:Q8_0", "--context", "4096") == 0
    assert gateway.pull == {"repo_id": REPO, "revision": "a" * 40, "filenames": ["demo-Q8_0.gguf"]}
    assert gateway.saved["model_path"] == f"{SNAPSHOT}/demo-Q8_0.gguf"
    assert gateway.saved["deployment"]["memory"] == {"context": 4096}
    assert ("POST", "/control/models/Demo-Q8_0/load") in gateway.calls
    assert gateway.chat["model"] == "Demo-Q8_0"
    assert capsys.readouterr().out == "hi\n"


def test_pull_saves_a_profile_without_loading(monkeypatch, capsys):
    monkeypatch.setattr(quickrun, "POLL_SECONDS", 0)
    gateway = Gateway()
    args = build_parser().parse_args(["pull", REPO])
    args.admin_token = "token"
    with httpx.Client(base_url="http://gateway/", transport=httpx.MockTransport(gateway)) as client:
        assert pull_model(client, args) == 0
    assert gateway.pull and gateway.saved and gateway.chat is None
    assert not any(path.endswith("/load") for _, path in gateway.calls)
    assert "engrai-server load Demo-Q4_K_M" in capsys.readouterr().out


def test_second_run_reuses_the_tuned_profile(monkeypatch):
    gateway = Gateway({"model_path": f"{SNAPSHOT}/demo-Q4_K_M.gguf", "routable": True})
    assert run(gateway, monkeypatch, REPO, "--no-chat") == 0
    assert gateway.pull is None and gateway.saved is None and gateway.chat is None
    assert gateway.calls[-1] == ("POST", "/control/models/Demo-Q4_K_M/load")


def test_profile_for_another_model_is_never_overwritten(monkeypatch):
    gateway = Gateway({"model_path": "/mine/demo-Q4_K_M.gguf", "routable": True})
    with pytest.raises(ClientError, match="--name"):
        run(gateway, monkeypatch, REPO)
    assert gateway.pull is None and gateway.saved is None


def test_failed_pull_saves_and_loads_nothing(monkeypatch):
    gateway = Gateway(outcome="failed")
    with pytest.raises(ClientError, match="disk full"):
        run(gateway, monkeypatch, REPO)
    assert gateway.saved is None
    assert not any(path.endswith("/load") for _, path in gateway.calls)


def test_saved_profile_id_skips_the_hub(monkeypatch, capsys):
    gateway = Gateway()
    assert run(gateway, monkeypatch, "my-profile", "--no-chat") == 0
    assert gateway.calls == [("POST", "/control/models/my-profile/load")]
    assert "http://gateway/v1  (model: my-profile)" in capsys.readouterr().out


def test_missing_gateway_says_how_to_start_one(monkeypatch, tmp_path, capsys):
    from engrai_server.settings import get_settings

    monkeypatch.setenv("ENGRAI_HOME", str(tmp_path))
    monkeypatch.delenv("ENGRAI_API_KEY", raising=False)
    monkeypatch.delenv("ENGRAI_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("ENGRAI_SERVER_URL", "http://127.0.0.1:1")
    try:
        assert main(["run", REPO]) == 1
    finally:
        get_settings.cache_clear()
    assert "engrai-server serve" in capsys.readouterr().err


MLX_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
MLX_VARIANT = variant("mlx", "4-bit", files=MLX_FILES, model_path=".")


def test_mlx_pull_saves_directory_with_native_deployment(monkeypatch):
    from engrai_server.domain.deployments import DeploymentProfile
    from engrai_server.engines.mlx import validate_deployment

    monkeypatch.setattr(quickrun, "POLL_SECONDS", 0)
    gateway = Gateway(variants=[MLX_VARIANT])
    args = build_parser().parse_args(["pull", REPO, "--format", "mlx"])
    args.admin_token = "token"
    with httpx.Client(base_url="http://gateway/", transport=httpx.MockTransport(gateway)) as client:
        assert pull_model(client, args) == 0
    assert gateway.requested_format == "mlx"
    assert gateway.pull == {"repo_id": REPO, "revision": "a" * 40, "filenames": MLX_FILES}
    assert gateway.saved["model_path"] == SNAPSHOT
    assert gateway.saved["format"] == "mlx"
    assert gateway.saved["prompt"]["template"] == "metadata"
    validate_deployment(DeploymentProfile.model_validate({
        **gateway.saved["deployment"], "id": "test", "model": "test",
    }))
    assert not any(path.endswith("/load") for _, path in gateway.calls)


def test_mlx_run_selects_a_directory_variant_and_loads(monkeypatch):
    chosen = variant("8bit", "8-bit", model_path="8bit", files=["8bit/" + name for name in MLX_FILES])
    gateway = Gateway(variants=[MLX_VARIANT, chosen])
    assert run(gateway, monkeypatch, REPO + ":8bit", "--format", "mlx", "--no-chat") == 0
    assert gateway.saved["model_path"] == SNAPSHOT + "/8bit"
    assert gateway.pull["filenames"] == chosen["files"]
    assert gateway.calls[-1] == ("POST", "/control/models/Demo-8-bit-mlx/load")


@pytest.mark.parametrize("directory", [".", "4bit"])
@pytest.mark.parametrize("routable", [True, False])
def test_mlx_reuses_or_repairs_saved_snapshot_without_rewriting(monkeypatch, directory, routable):
    old_snapshot = SNAPSHOT.replace("a" * 40, "b" * 40)
    location = old_snapshot if directory == "." else old_snapshot + "/" + directory
    chosen = {**MLX_VARIANT, "model_path": directory}
    gateway = Gateway({"format": "mlx", "model_path": location, "routable": routable}, variants=[chosen])
    assert run(gateway, monkeypatch, REPO, "--format", "mlx", "--no-chat") == 0
    assert gateway.saved is None
    if routable:
        assert gateway.pull is None
    else:
        assert gateway.pull["revision"] == "b" * 40


@pytest.mark.parametrize("profile", [
    {"model_path": SNAPSHOT, "format": "gguf", "routable": True},
    {"model_path": SNAPSHOT + "/other", "format": "mlx", "routable": True},
])
def test_mlx_does_not_reuse_different_format_or_directory(monkeypatch, profile):
    gateway = Gateway(profile, variants=[MLX_VARIANT])
    with pytest.raises(ClientError, match="--name"):
        run(gateway, monkeypatch, REPO, "--format", "mlx", "--no-chat")
    assert gateway.pull is None and gateway.saved is None


def test_mlx_rejects_unsupported_context_before_downloading(monkeypatch):
    gateway = Gateway(variants=[MLX_VARIANT])
    with pytest.raises(ClientError, match="native context"):
        run(gateway, monkeypatch, REPO, "--format", "mlx", "--context", "8192", "--no-chat")
    assert gateway.calls == []
