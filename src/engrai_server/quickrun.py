"""`engrai-server pull` and `run`: from a Hugging Face reference to a served model.

`pull` downloads and saves a profile; `run` does that, then loads and chats.

An HTTP client like terminal.py: the gateway does the Hub lookup, the download
and the load, so this works the same against a local or a remote gateway.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote

import httpx

from .terminal import ClientError, _spinner, _text_engine_name, bearer, json_object, profile_control, run_chat

HUB_PREFIX = re.compile(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/", re.I)
REFERENCE = re.compile(r"^([\w.-]+/[\w.-]+?)(?::(.+))?$")
# Not chat models on their own; only an exact filename selects one.
AUXILIARY = re.compile(r"(^|/)mtp[-/]|imatrix", re.I)
PREFERRED = ("Q4_K_M", "Q8_0")
DEFAULT_CONTEXT = 8192
POLL_SECONDS = 1.0


def parse_reference(value: str) -> tuple[str, str | None]:
    match = REFERENCE.match(HUB_PREFIX.sub("", value.strip()).rstrip("/"))
    if not match:
        raise ClientError("Write the model as owner/repo or owner/repo:QUANT, for example unsloth/Qwen3-4B-GGUF:Q4_K_M.")
    return match[1], match[2]


def _quant(label: str) -> str:
    return label.upper().removeprefix("UD-")


def choose_variant(variants: list[dict[str, Any]], tag: str | None) -> dict[str, Any]:
    """Pick one complete variant, or explain the choice. Never guess between two."""
    complete = [item for item in variants if item["complete"]]
    models = [item for item in complete if not AUXILIARY.search(item["id"])]
    if tag:
        wanted = tag.lower()
        tests = (
            (complete, lambda item: wanted in {item["id"].lower(), *(name.lower() for name in item["files"])}),
            (models, lambda item: item["quantization"].lower() == wanted),
            (models, lambda item: _quant(item["quantization"]) == _quant(tag)),
        )
    else:
        tests = (
            (models, lambda item: len(models) == 1),
            *((models, lambda item, label=label: _quant(item["quantization"]) == label) for label in PREFERRED),
        )
    matches: list[dict[str, Any]] = []
    for candidates, test in tests:
        matches = [item for item in candidates if test(item)]
        if matches:
            break
    if len(matches) == 1:
        return matches[0]
    problem = (
        f"{tag!r} matches more than one file" if tag and matches
        else f"No complete variant matches {tag!r}" if tag
        else "This repository needs an explicit variant"
    )
    listing = "\n".join(f"  {item['id']}  ({item['quantization']})" for item in matches or models)
    raise ClientError(f"{problem}. Add :QUANT, :FILENAME, or :VARIANT from:\n{listing or '  (no complete models)'}")


def profile_id(repo: str, variant: dict[str, Any]) -> str:
    base = re.sub(r"[-_.]GGUF$", "", repo.split("/")[1], flags=re.I)
    label = variant["quantization"]
    if label == "Unspecified":
        label = PurePosixPath(variant["id"]).stem
    suffix = "-mlx" if "model_path" in variant else ""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{base}-{label}{suffix}").lstrip("._-")[:128]


def _pull(client: httpx.Client, headers: dict[str, str], repo: str, commit: str, files: list[str]) -> str:
    """Download through the gateway and return its snapshot directory."""
    task = json_object(client.post("control/model-pulls", headers=headers, json={
        "repo_id": repo, "revision": commit, "filenames": files,
    }))["task"]
    tty = sys.stderr.isatty()
    if not tty:
        print(f"Downloading {repo} ({len(files)} file(s))...", file=sys.stderr)
    try:
        while task["status"] not in {"completed", "failed", "cancelled", "interrupted"}:
            time.sleep(POLL_SECONDS)
            tasks = json_object(client.get("control/model-pulls", headers=headers))["tasks"]
            task = next((item for item in tasks if item["id"] == task["id"]), None)
            if task is None:
                raise ClientError("The gateway no longer reports this download.")
            if tty and task["bytes_total"]:
                done, total = task["bytes_completed"], task["bytes_total"]
                print(f"\r\033[2KDownloading {repo}  {done / 1e9:.2f} / {total / 1e9:.2f} GB  ({done * 100 // total}%)",
                      end="", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        client.delete(f"control/model-pulls/{task['id']}", headers=headers)
        print("\nCancel requested; a file already in transfer may still finish.", file=sys.stderr)
        raise
    finally:
        if tty:
            print(file=sys.stderr)
    if task["status"] != "completed":
        raise ClientError(f"Download {task['status']}: {task.get('error') or 'stopped'}")
    return task["snapshot_path"]


def ensure_profile(client: httpx.Client, args: argparse.Namespace) -> str:
    """Return a saved profile for args.model, downloading and creating it if needed."""
    headers = bearer(args.admin_token, "ENGRAI_ADMIN_TOKEN")
    repo, tag = parse_reference(args.model)
    format = args.format
    if format == "mlx" and args.context is not None:
        raise ClientError("--context applies to GGUF models. MLX uses the model's native context.")
    found = json_object(client.get("control/model-browser/variants", headers=headers,
                                   params={"repo": repo, "format": format}))
    repo = found["repo_id"]
    variant = choose_variant(found["variants"], tag)
    files = variant["files"]
    relative = variant["model_path"] if format == "mlx" else files[0]
    name = args.name or profile_id(repo, variant)
    path = f"control/profiles/{quote(name, safe='')}"

    response = client.get(path, headers=headers)
    if response.status_code != 404:
        # An existing profile may carry the owner's tuning, so it is only ever
        # reused, never rewritten, and never repointed at a different model.
        existing = json_object(response)["profile"]
        location = str(existing["model_path"]).rstrip("/")
        _, marker, cached = location.partition(f"/models--{repo.replace('/', '--')}/snapshots/")
        commit, _, saved_relative = cached.partition("/")
        if (not marker or not commit or (saved_relative or ".") != relative
                or existing.get("format", "gguf") != format):
            raise ClientError(f"Profile {name!r} already exists for another model. Pass --name to choose a new ID.")
        if existing["routable"]:
            if args.context:
                print(f"Using saved profile {name}; --context applies only to new profiles.", file=sys.stderr)
            return name
        _pull(client, headers, repo, commit, files)
        return name

    snapshot = _pull(client, headers, repo, found["commit_hash"], files)
    json_object(client.put(path, headers=headers, json={
        "name": name,
        "model_path": str(PurePosixPath(snapshot) / relative),
        "format": format,
        "mmproj_path": None,
        "notes": f"Created by engrai-server {args.command} from {repo}",
        # The web UI's new-profile defaults, with a smaller context so a first
        # run fits more machines.
        "prompt": {"template": "metadata" if format == "mlx" else "jinja", "adapter": "auto", "thinking": True},
        "deployment": {
            **({"engine": "mlx-lm", "compute": {"backend": "mlx"}} if format == "mlx" else {}),
            **({"memory": {"context": args.context or DEFAULT_CONTEXT}} if format == "gguf" else {}),
            "generation": {"default_tokens": 2048, "reasoning_effort": "low"},
        },
    }))
    print(f"Saved profile {name}.", file=sys.stderr)
    return name


def pull_model(client: httpx.Client, args: argparse.Namespace) -> int:
    client.get("healthz")  # see run_model
    name = ensure_profile(client, args)
    print(f"{name} is ready. Load it with: engrai-server load {name}")
    return 0


def run_model(client: httpx.Client, args: argparse.Namespace) -> int:
    # A stopped gateway has also removed its local token, so without this probe
    # the user would be told to set credentials instead of to start the server.
    client.get("healthz")
    if not args.no_chat:
        bearer(args.api_key, "ENGRAI_API_KEY")  # fail before a long download
    # A bare word is a saved profile ID; Hub repositories always contain "/".
    args.profile = ensure_profile(client, args) if "/" in args.model else args.model
    with _spinner(f"Revving up {_text_engine_name()} & loading {args.profile}..."):
        profile_control(client, args.admin_token, args.profile)
    print(f"Loaded {args.profile}.", file=sys.stderr)
    if args.no_chat:
        print(f"Web interface: {client.base_url}\nOpenAI-compatible API: {client.base_url}v1  (model: {args.profile})")
        return 0
    return run_chat(client, args)
