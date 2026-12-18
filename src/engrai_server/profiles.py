from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .domain.models import PromptPolicy


PROFILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ProfileError(ValueError):
    pass


def mlx_model_files(directory: Path) -> list[Path]:
    """List required local assets, including every indexed weight shard."""
    files = [directory / "config.json", directory / "tokenizer_config.json"]
    tokenizers = [directory / name for name in ("tokenizer.json", "tokenizer.model")]
    files.append(next((path for path in tokenizers if path.is_file()), tokenizers[0]))
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        try:
            names = set(json.loads(index.read_text())["weight_map"].values())
            if not names or any(
                not isinstance(name, str) or Path(name).name != name
                or not name.endswith(".safetensors") for name in names
            ):
                raise ValueError("invalid shard names")
            files.extend(directory / name for name in sorted(names))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise ProfileError("Invalid MLX safetensors shard index") from None
    else:
        files.extend(sorted(directory.glob("*.safetensors")) or [directory / "model.safetensors"])
    return files


@dataclass(frozen=True, slots=True)
class RouteProfile:
    """One client-facing route: a model file plus its prompt policy.

    Everything about how the route is launched (devices, context, cache,
    generation defaults) lives in its typed deployment, stored separately.
    """

    id: str
    filename: str
    path: Path
    name: str
    model_path: Path
    prompt: PromptPolicy | None
    notes: str
    modified_at: float
    mmproj_path: Path | None = None
    format: str = "gguf"

    @property
    def required_paths(self) -> list[Path]:
        if self.format == "mlx":
            return mlx_model_files(self.model_path)
        return [self.model_path] + ([self.mmproj_path] if self.mmproj_path else [])

    @property
    def routable(self) -> bool:
        if self.format == "mlx":
            return self.model_path.is_absolute() and self.model_path.is_dir() and not self.missing_paths
        return not self.missing_paths and all(
            path.is_absolute() and path.suffix.lower() == ".gguf"
            for path in self.required_paths
        )

    @property
    def missing_paths(self) -> list[Path]:
        try:
            return [path for path in self.required_paths if not path.is_file()]
        except ProfileError:
            return [self.model_path / "model.safetensors.index.json"]

    def public_dict(self) -> dict[str, Any]:
        size_gb = None
        if self.model_path.is_file():
            try:
                size_gb = round(self.model_path.stat().st_size / 1_000_000_000, 2)
            except OSError:
                pass
        elif self.format == "mlx":
            try:
                size_gb = round(sum(path.stat().st_size for path in self.required_paths) / 1_000_000_000, 2)
            except (OSError, ProfileError):
                pass
        return {
            "id": self.id,
            "filename": self.filename,
            "name": self.name,
            "model_path": str(self.model_path),
            "format": self.format,
            "model_filename": self.model_path.name,
            "mmproj_path": str(self.mmproj_path) if self.mmproj_path else None,
            "prompt": self.prompt.model_dump(mode="json") if self.prompt else None,
            "size_gb": size_gb,
            # Filled in from the route's deployment by the control plane.
            "context_tokens": 0,
            "gpu_layers": 0,
            "quantization": "MLX" if self.format == "mlx" else infer_quantization(self.model_path.name),
            "routable": self.routable,
            "missing_paths": [str(path) for path in self.missing_paths],
            "notes": self.notes,
            "modified_at": self.modified_at,
        }


def prettify_model_name(filename: str) -> str:
    name = re.sub(r"\.gguf$", "", filename, flags=re.IGNORECASE)
    name = re.sub(
        r"[-_.](?:UD-)?(?:IQ\d(?:_[A-Z]+)?|Q\d(?:_[A-Z0-9]+)+|F16|BF16)$",
        "",
        name,
        flags=re.IGNORECASE,
    )
    return name.replace("_", " ").replace("-", " ").strip() or filename


def infer_quantization(filename: str) -> str:
    match = re.search(
        r"(?:UD-)?(?:IQ\d(?:_[A-Z]+)?|Q\d(?:_[A-Z0-9]+)+|F16|BF16)(?=\.gguf$)",
        filename,
        flags=re.IGNORECASE,
    )
    return match.group(0).upper() if match else "GGUF"


def _projector_path(value: Any, model: Path) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ProfileError("Projector path must be an absolute .gguf file or null")
    path = Path(value)
    if not path.is_absolute() or path.suffix.lower() != ".gguf":
        raise ProfileError("Projector path must be an absolute .gguf file or null")
    if path.resolve() == model.resolve():
        raise ProfileError("Projector and model must be different files")
    return path


class ProfileStore:
    def __init__(self, directory: Path, search_roots: list[Path]):
        self.directory = directory.resolve()
        self.search_roots = search_roots
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, profile_id: str) -> Path:
        if not PROFILE_ID.fullmatch(profile_id):
            raise ProfileError(
                "Route ID must use letters, numbers, dots, dashes, or underscores"
            )
        path = (self.directory / f"{profile_id}.json").resolve()
        if path.parent != self.directory:
            raise ProfileError("Profile path escapes the configured directory")
        return path

    def get(self, profile_id: str) -> RouteProfile:
        path = self._path(profile_id)
        if not path.is_file():
            raise KeyError(profile_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProfileError(f"Cannot read {path.name}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ProfileError(f"{path.name} must contain one JSON object")
        if payload.get("schema_version") != 2:
            raise ProfileError(
                f"{path.name} uses unsupported schema_version "
                f"{payload.get('schema_version')!r}; recreate the route in the web UI"
            )
        model_path = payload.get("model_path")
        if not isinstance(model_path, str) or not model_path:
            raise ProfileError(f"{path.name} has no model_path")
        model_format = payload.get("format", "gguf")
        if not isinstance(model_format, str) or model_format not in {"gguf", "mlx"}:
            raise ProfileError("Model format must be gguf or mlx")
        return RouteProfile(
            id=profile_id,
            filename=path.name,
            path=path,
            name=str(payload.get("name") or prettify_model_name(Path(model_path).name)),
            model_path=Path(model_path),
            prompt=PromptPolicy.model_validate(payload["prompt"])
            if isinstance(payload.get("prompt"), dict)
            else None,
            notes=str(payload.get("notes") or ""),
            modified_at=path.stat().st_mtime,
            mmproj_path=_projector_path(payload.get("mmproj_path"), Path(model_path)),
            format=model_format,
        )

    def list(self) -> list[RouteProfile]:
        profiles: list[RouteProfile] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                profiles.append(self.get(path.stem))
            except ProfileError:
                continue
        return profiles

    def resolve(self, profile_id: str) -> RouteProfile:
        profile = self.get(profile_id)
        if not profile.routable:
            raise ProfileError(
                f"Route {profile_id!r} does not point to a readable {profile.format.upper()} model"
                " and its required assets; missing files: "
                + ", ".join(str(path) for path in profile.missing_paths)
            )
        return profile

    def save(
        self,
        profile_id: str,
        *,
        name: str,
        model_path: str,
        prompt: PromptPolicy | dict[str, Any] | None = None,
        notes: str = "",
        mmproj_path: str | None = None,
        format: str = "gguf",
    ) -> RouteProfile:
        model = Path(model_path)
        if not model.is_absolute():
            raise ProfileError("Model path must be absolute")
        if not isinstance(format, str) or format not in {"gguf", "mlx"}:
            raise ProfileError("Model format must be gguf or mlx")
        if format == "gguf" and model.suffix.lower() != ".gguf":
            raise ProfileError("Model path must end in .gguf")
        if format == "mlx":
            if not model.is_dir() or any(not path.is_file() for path in mlx_model_files(model)):
                raise ProfileError("MLX requires a complete local model directory with config, tokenizer and safetensors weights")
            if mmproj_path:
                raise ProfileError("MLX text models do not use GGUF projectors")
        projector = _projector_path(mmproj_path, model)
        prompt_policy = (
            prompt
            if isinstance(prompt, PromptPolicy)
            else PromptPolicy.model_validate(prompt)
            if prompt is not None
            else None
        )
        payload: dict[str, Any] = {
            "schema_version": 2,
            "name": name.strip() or prettify_model_name(model.name),
            "model_path": str(model),
            "format": format,
            "notes": notes.strip(),
        }
        if prompt_policy:
            payload["prompt"] = prompt_policy.model_dump(mode="json")
        if projector is not None:
            payload["mmproj_path"] = str(projector)
        path = self._path(profile_id)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
        return self.get(profile_id)

    def discover_models(self) -> list[dict[str, Any]]:
        # In the Hugging Face cache the real bytes live in blobs/ under
        # content-hash names with no extension, and snapshots/<rev>/ holds
        # symlinks with the real filenames. Globbing for *.gguf therefore sees
        # each file exactly once, through the snapshot, which is also the path
        # a profile should store.
        discovered: dict[str, dict[str, Any]] = {}
        for root in self.search_roots:
            if not root.exists():
                continue
            for config in root.rglob("config.json"):
                directory = config.parent
                try:
                    files = mlx_model_files(directory)
                    if any(not path.is_file() for path in files):
                        continue
                    size = sum(path.stat().st_size for path in files)
                except (OSError, ProfileError):
                    continue
                discovered[str(directory)] = {
                    "path": str(directory), "filename": directory.name,
                    "name": directory.name, "quantization": "MLX", "format": "mlx",
                    "size_gb": round(size / 1_000_000_000, 2), "kind": "text",
                }
            for path in root.rglob("*.gguf"):
                try:
                    resolved = path.resolve(strict=True)
                    stat = resolved.stat()
                except OSError:
                    continue
                lower = path.name.lower()
                if "mmproj" in lower:
                    kind = "projector"
                elif path.parent.name.lower() == "mtp" or lower.startswith("mtp-"):
                    kind = "draft"
                elif "flux" in lower:
                    kind = "image"
                elif "embed" in lower:
                    # Encoders for the ledger's index; they cannot serve chat.
                    kind = "embedding"
                else:
                    kind = "text"
                discovered[str(path)] = {
                    "path": str(path),
                    "filename": path.name,
                    "name": prettify_model_name(path.name),
                    "quantization": infer_quantization(path.name),
                    "size_gb": round(stat.st_size / 1_000_000_000, 2),
                    "kind": kind,
                    "format": "gguf",
                }
        return sorted(
            discovered.values(),
            key=lambda item: (item["kind"] != "text", item["name"].lower()),
        )
