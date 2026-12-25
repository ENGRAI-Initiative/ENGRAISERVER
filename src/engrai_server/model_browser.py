"""Read-only Hub discovery. File variants are not runtime compatibility claims."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import validate_repo_id

from .model_downloads import DownloadError, ModelPullRequest


SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)
QUANT = re.compile(
    r"(?<![A-Z0-9])((?:UD-)?(?:IQ|TQ|Q)\d+(?:_[A-Z0-9]+)*|BF16|FP?16|FP?32|MXFP4)(?![A-Z0-9])",
    re.I,
)
MLX_SHARD = re.compile(r"^(.*)-(\d+)-of-(\d+)\.safetensors$")
MLX_BITS = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)[-_]?(?:bits?|bpw)(?![a-z])", re.I)


def model_format(value: str) -> str:
    if value not in {"gguf", "mlx"}:
        raise DownloadError("Model format must be gguf or mlx")
    return value


def repository_id(value: str) -> str:
    value = value.strip()
    if "://" in value:
        url = urlsplit(value)
        if url.scheme != "https" or url.netloc not in {"huggingface.co", "www.huggingface.co", "hf.co"}:
            raise DownloadError("Paste a Hugging Face model page or owner/name.")
        value = "/".join(url.path.strip("/").split("/")[:2])
    validate_repo_id(value)
    if "/" not in value:
        raise DownloadError("Choose a model repository written as owner/name.")
    return value


def gguf_variants(siblings: list[Any]) -> list[dict[str, Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for file in siblings:
        name = file.rfilename
        if not name.lower().endswith(".gguf"):
            continue
        # Keep multimodal projectors out of the model/quant list. They are not
        # standalone models and must not be mistaken for another F16 variant.
        if "mmproj" in name.lower():
            continue
        ModelPullRequest.valid_filenames([name])
        match = SHARD.match(name)
        key = match[1] + ".gguf" if match else name
        groups[key].append(file)
    variants = []
    for key, files in sorted(groups.items()):
        files.sort(key=lambda file: file.rfilename)
        shards = [SHARD.match(file.rfilename) for file in files]
        complete = True
        if any(shards):
            counts = {int(match[3]) for match in shards if match}
            indices = {int(match[2]) for match in shards if match}
            complete = (
                all(shards) and len(counts) == 1 and len(indices) == len(files)
                and len(files) == next(iter(counts))
                and min(indices) == 1 and max(indices) == len(files)
            )
        quant = QUANT.search(PurePosixPath(key).stem) or QUANT.search(key)
        sizes = [getattr(file, "size", None) for file in files]
        variants.append({
            "id": key,
            "quantization": quant[1].upper() if quant else "Unspecified",
            "files": [file.rfilename for file in files],
            "bytes_total": sum(sizes) if all(size is not None for size in sizes) else None,
            "complete": complete,
        })
    return variants


class ModelBrowser:
    def __init__(self, api: Any = None, file_download: Any = hf_hub_download, *, cache_dir: Path | None = None):
        self.api = api if api is not None else HfApi()
        self.file_download = file_download
        self.cache_dir = cache_dir

    def search(self, query: str, format: str = "gguf") -> dict[str, Any]:
        model_format(format)
        query = query.strip()
        if not query:
            raise DownloadError("Enter a model name or Hugging Face model page.")
        if "/" in query:
            info = self.api.model_info(repository_id(query), timeout=15)
            suffix = ".gguf" if format == "gguf" else ".safetensors"
            models = [info] if any(f.rfilename.lower().endswith(suffix) for f in info.siblings or []) else []
        else:
            models = self.api.list_models(search=query, filter=format, sort="downloads", limit=20)
        return {"models": [
            {"repo_id": model.id, "downloads": getattr(model, "downloads", 0) or 0}
            for model in models
        ]}

    def variants(self, repo: str, format: str = "gguf") -> dict[str, Any]:
        model_format(format)
        repo = repository_id(repo)
        info = self.api.model_info(repo, files_metadata=True, timeout=15)
        if not info.sha:
            raise DownloadError("The repository did not return an immutable revision.")
        variants = (gguf_variants(info.siblings or []) if format == "gguf"
                    else self._mlx_variants(repo, info.sha, info.siblings or []))
        if not variants:
            raise DownloadError(f"No standalone {format.upper()} model files found in this repository.")
        return {"repo_id": repo, "commit_hash": info.sha, "format": format, "variants": variants}

    def _mlx_variants(self, repo: str, commit: str, siblings: list[Any]) -> list[dict[str, Any]]:
        """Each self-contained directory is one MLX variant, never one weight shard."""
        by_name = {file.rfilename: file for file in siblings}
        ModelPullRequest.valid_filenames(list(by_name))
        directories = sorted({PurePosixPath(name).parent for name in by_name
                              if PurePosixPath(name).name == "config.json"})
        variants = []
        for directory in directories:
            local = {PurePosixPath(name).name: file for name, file in by_name.items()
                     if PurePosixPath(name).parent == directory}
            weights = {name for name in local if name.endswith(".safetensors")}
            if not weights:
                continue
            complete = ("tokenizer_config.json" in local
                        and bool({"tokenizer.json", "tokenizer.model"} & local.keys()))
            groups: dict[str, list[Any]] = defaultdict(list)
            for name in weights:
                if match := MLX_SHARD.match(name):
                    groups[match[1]].append(match)
            for shards in groups.values():
                totals = {int(match[3]) for match in shards}
                indices = {int(match[2]) for match in shards}
                complete &= (len(totals) == 1 and totals == {len(shards)}
                             and indices == set(range(1, len(shards) + 1)))
            if "model.safetensors.index.json" in local:
                # Read only the small shard index, at the same immutable commit
                # as the eventual pull. This also catches nonstandard shard names.
                index = self.file_download(repo_id=repo, revision=commit,
                                           cache_dir=self.cache_dir,
                                           filename=str(directory / "model.safetensors.index.json"))
                try:
                    required = set(json.loads(Path(index).read_text())["weight_map"].values())
                    complete &= bool(required) and required <= weights
                except (ValueError, KeyError, TypeError, AttributeError):
                    complete = False
            # Include tokenizer sidecars and chat templates, but no pickle
            # checkpoints or repository Python code.
            files = [file for name, file in local.items()
                     if PurePosixPath(name).suffix in {".safetensors", ".json", ".model", ".txt", ".jinja", ".tiktoken", ".vocab"}]
            files.extend(file for name, file in by_name.items()
                         if PurePosixPath(name).parent == directory / "chat_templates"
                         and name.endswith(".jinja"))
            filenames = sorted(file.rfilename for file in files)
            ModelPullRequest.valid_filenames(filenames)
            sizes = [getattr(file, "size", None) for file in files]
            quant = MLX_BITS.search(str(directory) if directory != PurePosixPath(".") else repo.split("/")[1])
            variants.append({
                "id": str(directory),
                "model_path": str(directory),
                "quantization": f"{quant[1]}-bit" if quant else "MLX",
                "files": filenames,
                "bytes_total": sum(sizes) if all(size is not None for size in sizes) else None,
                "complete": bool(complete),
            })
        return variants
