"""Launch contract for the pinned, private MLX-LM text worker."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from ..domain.deployments import ComputePolicy, DeploymentProfile, MemoryPolicy
from ..domain.models import ModelManifest
from .protocol import EngineCapabilities, LaunchSpec


def validate_deployment(deployment: DeploymentProfile) -> None:
    if deployment.engine != "mlx-lm" or deployment.compute.backend not in {"auto", "mlx"}:
        raise ValueError("MLX models require the mlx-lm engine and auto or mlx backend")
    compute = deployment.compute.model_dump(exclude={"backend"})
    if compute != ComputePolicy().model_dump(exclude={"backend"}):
        raise ValueError("MLX manages unified memory; llama.cpp device and GPU controls are unsupported")
    if deployment.memory != MemoryPolicy():
        raise ValueError("MLX uses model context and native prompt caching; llama.cpp memory controls are unsupported")
    if deployment.advanced.extra_arguments:
        raise ValueError("MLX does not accept extra worker arguments")


class MlxAdapter:
    id = "mlx-lm"

    def __init__(self, executable: Path, *, version: str | None = None):
        self.executable = executable
        self.version = version

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(self.id, self.version, ("mlx",), frozenset({"chat", "completion"}))

    def compile(
        self, manifest: ModelManifest, deployment: DeploymentProfile,
        artifacts: Mapping[str, Path], *, host: str, port: int,
    ) -> LaunchSpec:
        validate_deployment(deployment)
        if deployment.engine_version is not None and deployment.engine_version != self.version:
            raise ValueError("MLX runtime version does not match the deployment's pinned version")
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("MLX workers must bind to loopback")
        if manifest.format != "safetensors" or manifest.task not in {"chat", "completion"}:
            raise ValueError("MLX requires a local text model directory with safetensors weights")
        if manifest.required_engine_capabilities:
            raise ValueError("This MLX worker supports text chat and completion only")
        model = artifacts["model"]
        if not model.is_absolute() or not model.is_dir():
            raise ValueError("MLX model path must be an absolute model directory")
        if manifest.prompt and manifest.prompt.template != "metadata":
            raise ValueError("MLX uses the tokenizer's metadata chat template")
        arguments = ["--model", str(model), "--host", host, "--port", str(port),
                     "--decode-concurrency", "1", "--prompt-concurrency", "1"]
        if deployment.generation.default_tokens is not None:
            arguments += ["--max-tokens", str(deployment.generation.default_tokens)]
        kwargs: dict[str, object] = {"enable_thinking": bool(manifest.prompt and manifest.prompt.thinking)}
        if deployment.generation.reasoning_effort:
            kwargs["reasoning_effort"] = deployment.generation.reasoning_effort
        arguments += ["--chat-template-args", json.dumps(kwargs)]
        return LaunchSpec(self.executable, tuple(arguments), {
            "ENGRAI_MLX_ROUTE": deployment.id,
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        })
