"""ENGRAI's frozen MLX entrypoint. MLX imports stay outside the gateway."""

from __future__ import annotations

import os
from pathlib import Path


def configure_server(server, route: str) -> None:
    """Constrain upstream's on-demand loader to the supervisor's chosen model."""
    provider = server.ModelProvider
    generator = server.ResponseGenerator

    class LocalModelProvider(provider):
        def __init__(self, args):
            if not args.model or not Path(args.model).is_absolute() or not Path(args.model).is_dir():
                raise ValueError("ENGRAI MLX requires an absolute local model directory")
            super().__init__(args)

        def load(self, model_path, adapter_path=None, draft_model_path=None):
            if model_path not in {route, "default_model"}:
                raise ValueError("Model is not assigned to this worker")
            if adapter_path is not None or draft_model_path not in {None, "default_model"}:
                raise ValueError("Adapters and draft models are not enabled in this worker")
            return super().load("default_model", None, "default_model")

    class LoadedModelGenerator(generator):
        @property
        def is_healthy(self):
            # Upstream considers the generation thread healthy while it is
            # still loading weights. ENGRAI must wait for the model as well.
            return super().is_healthy and self.model_provider.model is not None

    server.ModelProvider = LocalModelProvider
    server.ResponseGenerator = LoadedModelGenerator


def main() -> None:
    from mlx_lm import server

    configure_server(server, os.environ.get("ENGRAI_MLX_ROUTE", "default_model"))
    server.main()
