# GGUF and MLX in one Apple Silicon bundle

The `macos-aarch64-metal` bundle includes both llama.cpp for GGUF models and
MLX-LM for MLX model directories. It packages the Python interpreter and MLX
libraries; users do not need to install Python or switch app builds. Image
generation continues to use stable-diffusion.cpp with Metal.

Install the normal Apple Silicon release once it includes this support:

```sh
curl -fsSL https://get-server.engrai.app/install.sh | sh
engrai-server serve
```

GGUF is the default in **New Model Profile**. To opt into MLX, choose
**MLX model directory (Apple Silicon)** and select a complete local directory,
including `config.json`, `tokenizer_config.json`, the tokenizer and every
`.safetensors` shard. Enter its absolute path or add its parent to the search
directories. Hugging Face snapshot directories with cache symlinks work.

To download from Hugging Face in the UI, choose **MLX** under **Download
Models → Model format**, search by name or paste a repository URL, and review
the download. Each MLX variant is a complete model directory: weights,
configuration, tokenizer files, and chat templates. Repositories containing
separate self-contained model subdirectories offer those as separate variants.
After the download completes, select the directory in a new MLX profile.

The CLI can download and save the profile, or also load it and start a chat:

```sh
engrai-server pull mlx-community/Qwen3-0.6B-4bit --format mlx
engrai-server run mlx-community/Qwen3-0.6B-4bit --format mlx
```

GGUF remains the default for `pull` and `run`. MLX profiles use the tokenizer's
chat template and native model context; `--context` applies only to GGUF.
For repositories with multiple variants, append `:VARIANT` using the directory
name or quantization shown by the CLI. Downloads are pinned to the inspected
commit, include all weight shards, and appear in the shared model library.
Hub discovery checks file completeness, not architecture support in MLX-LM.

Save GGUF and MLX profiles together and load either through the UI or its
model ID in `/v1/chat/completions` or `/v1/completions`. The model format selects
the worker automatically. Switching formats stops the previous text worker
before loading the next, so both sets of chat weights are not kept resident.
Both ordinary and streaming responses are supported. MLX uses its tokenizer's
chat template; thinking and reasoning controls depend on that template.

The workers have independent verified runtime records:

- `engrai-text`: llama.cpp for GGUF chat and the ledger's embedding worker.
- `engrai-mlx`: MLX-LM, started when an MLX profile is loaded.
- `engrai-image`: stable-diffusion.cpp for image generation.

Ledger embeddings remain available through llama.cpp even while chat uses
MLX. Installing or updating the MLX runtime does not replace the GGUF runtime.
Stop the gateway before updating runtime bundles. Inspect them separately:

```sh
engrai-server runtime status --runtime text
engrai-server runtime status --runtime mlx
engrai-server runtime status --runtime image
```

This MLX integration supports local text inference. GGUF projectors,
multimodal input, llama.cpp launch
arguments and its context/device/cache controls are not supported by the MLX
worker. MLX manages unified memory and native prompt caching. GGUF profiles
retain their existing controls and supported multimodal features.

## Building and qualification

Build on an Apple Silicon Mac with GPU access. The source lock pins MLX-LM
0.32.2 to a full commit; the builder checks Git provenance and pins MLX to
0.32.2. MLX dependencies are installed only in the worker build environment.

```sh
uv sync --frozen --extra dev
uv run --frozen python scripts/fetch-engine-sources.py
uv run --frozen python scripts/build-runtime.py --engine llama.cpp --backend metal
uv run --frozen python scripts/build-runtime.py --engine stable-diffusion.cpp --backend metal
uv run --frozen --with pyinstaller==6.22.3 --with mlx==0.32.2 \
  --with 'mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@93e6d4a6447b3080861985947f0820e76fcb957d' \
  python scripts/build-mlx-runtime.py
uv run --frozen --with pyinstaller==6.22.3 python scripts/build-cli-bundle.py \
  --text-runtime dist/runtime/engrai-text-<text-version>-macos-aarch64-metal.tar.gz \
  --image-runtime dist/runtime/engrai-image-<image-version>-macos-aarch64-metal.tar.gz \
  --mlx-runtime dist/runtime/engrai-mlx-engrai-mlx1-macos-aarch64-mlx.tar.gz
```

Replace the version placeholders with the filenames produced by the builds.
Apple Silicon Metal packaging requires all three runtimes. Every worker
payload file is checksummed. The MLX runtime includes source provenance,
dependency versions and license notices. The relocated standalone CLI must
verify all three runtimes and run each worker's `--help`.

The MLX builder explicitly copies `mlx/lib/mlx.metallib` from the pinned
`mlx-metal` wheel beside every bundled `libmlx.dylib` before generating the
checksum manifest. MLX resolves this shader relative to the loaded dylib;
collecting Python package data alone does not guarantee the frozen layout.
The worker's `--help` smoke check runs from an empty working directory without
the build environment's Python or dynamic-library search paths.

Run model-loading and streaming qualification on that Mac:

```sh
ENGRAI_TEST_MLX_BUNDLE=dist/cli/engrai-server-macos-aarch64-metal.tar.gz \
  uv run --frozen pytest tests/test_mlx.py -k real_mlx_bundle
```

This downloads pinned Qwen3 0.6B models in GGUF and MLX formats into a temporary
test cache, relocates the bundle and tests GGUF → MLX → GGUF switching with
ordinary and streaming chat. CI runs it before publishing. The Metal matrix
entry defaults to `macos-15-xlarge`; configure the repository variable
`ENGRAI_MLX_RUNNER` to use another Apple Silicon runner with GPU access.
GitHub larger runners require availability in the repository's Actions plan.
Linux contract tests cannot qualify the frozen Mac workers or Metal kernels.
