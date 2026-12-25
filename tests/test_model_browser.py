from types import SimpleNamespace as Item

import pytest

from engrai_server.model_browser import ModelBrowser, gguf_variants, repository_id


def file(name, size=100):
    return Item(rfilename=name, size=size)


def test_variants_group_shards_without_merging_distinct_models():
    variants = gguf_variants([
        file("a-Q4_K_M-00002-of-00002.gguf"),
        file("a-Q4_K_M-00001-of-00002.gguf"),
        file("b-Q4_K_M.gguf"), file("a-Q8_0.gguf", 300),
        file("mmproj-F16.gguf"), file("config.json"), file("weights.safetensors"),
    ])
    assert len(variants) == 3
    assert variants[0]["quantization"] == "Q4_K_M"
    assert variants[0]["bytes_total"] == 200
    assert variants[0]["complete"]
    assert variants[0]["files"] == ["a-Q4_K_M-00001-of-00002.gguf", "a-Q4_K_M-00002-of-00002.gguf"]
    assert variants[2]["id"] == "b-Q4_K_M.gguf"


def test_incomplete_and_inconsistent_shards_are_not_selectable():
    for names in [
        ["a-Q4-00001-of-00002.gguf"],
        ["a-Q4-00001-of-00002.gguf", "a-Q4-00002-of-00003.gguf"],
        ["a-Q4-00000-of-00002.gguf", "a-Q4-00001-of-00002.gguf"],
        ["a-Q4.gguf", "a-Q4-00001-of-00001.gguf"],
    ]:
        assert not gguf_variants([file(name) for name in names])[0]["complete"]


@pytest.mark.parametrize("name,quant", [
    ("model-UD-IQ2_XXS.gguf", "UD-IQ2_XXS"),
    ("model-BF16.GGUF", "BF16"), ("Q4_K_M/model.gguf", "Q4_K_M"),
    ("model-fp16.gguf", "FP16"),
    ("model-MXFP4.gguf", "MXFP4"), ("model.gguf", "Unspecified"),
])
def test_quant_labels_and_unknown_sizes(name, quant):
    variant = gguf_variants([file(name, None)])[0]
    assert variant["quantization"] == quant
    assert variant["bytes_total"] is None


def test_hub_search_is_filtered_and_bounded_and_variants_pin_commit():
    class Hub:
        def list_models(self, **kwargs):
            assert kwargs == {"search": "llama", "filter": "gguf", "sort": "downloads", "limit": 20}
            return [Item(id="owner/model", downloads=123)]

        def model_info(self, repo, **kwargs):
            assert repo == "owner/model"
            assert kwargs == {"files_metadata": True, "timeout": 15}
            return Item(sha="a" * 40, siblings=[file("model-Q4_K_M.gguf")])

    browser = ModelBrowser(Hub())
    assert browser.search("llama")["models"] == [{"repo_id": "owner/model", "downloads": 123}]
    assert browser.variants("owner/model")["commit_hash"] == "a" * 40


def test_direct_model_page_search_and_empty_repository():
    class Hub:
        def model_info(self, repo, **kwargs):
            assert repo == "owner/model"
            return Item(id=repo, sha="a" * 40, siblings=[file("README.md")])
    browser = ModelBrowser(Hub())
    assert browser.search("https://huggingface.co/owner/model")["models"] == []
    with pytest.raises(ValueError, match="No standalone GGUF"):
        browser.variants("owner/model")


@pytest.mark.parametrize("value", ["https://evil.test/owner/model", "https://huggingface.co.evil.test/a/b", "../escape", "owner/model/other"])
def test_repository_validation(value):
    with pytest.raises(ValueError):
        repository_id(value)


def test_repository_page_normalization():
    assert repository_id("https://huggingface.co/owner/model/tree/main") == "owner/model"


def mlx_files(prefix="", weights=None):
    names = ["config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"]
    return [file(prefix + name) for name in names + (weights or ["model.safetensors"])]


def test_mlx_search_uses_hub_filter_and_direct_pages_accept_untagged_models():
    class Hub:
        def list_models(self, **kwargs):
            assert kwargs == {"search": "qwen", "filter": "mlx", "sort": "downloads", "limit": 20}
            return [Item(id="owner/qwen-4bit", downloads=10)]

        def model_info(self, repo, **kwargs):
            return Item(id=repo, sha="c" * 40, siblings=mlx_files())

    browser = ModelBrowser(Hub())
    assert browser.search("qwen", "mlx")["models"][0]["repo_id"] == "owner/qwen-4bit"
    assert browser.search("https://huggingface.co/owner/qwen-4bit", "mlx")["models"]
    assert browser.search("owner/qwen-4bit", "gguf")["models"] == []


def test_mlx_directory_contains_weights_tokenizer_and_templates_but_no_other_checkpoints():
    siblings = mlx_files() + [file(name) for name in [
        "tokenizer.model", "added_tokens.json", "generation_config.json", "merges.txt", "vocab.json",
        "chat_templates/tool_use.jinja", "README.md", "model.gguf", "pytorch_model.bin", "model.py",
    ]]
    browser = ModelBrowser(Item(model_info=lambda *a, **kw: Item(sha="a" * 40, siblings=siblings)))
    found = browser.variants("owner/demo-4bit", "mlx")
    assert found["format"] == "mlx" and found["commit_hash"] == "a" * 40
    chosen, = found["variants"]
    assert chosen["id"] == "." and chosen["model_path"] == "."
    assert chosen["quantization"] == "4-bit" and chosen["complete"]
    assert set(chosen["files"]) == {f.rfilename for f in siblings[:-4]}
    assert chosen["bytes_total"] == len(chosen["files"]) * 100


def test_mlx_subdirectories_are_separate_variants_and_unknown_size_is_preserved():
    siblings = mlx_files("4bit/") + mlx_files("8bit/")
    siblings[0].size = None
    browser = ModelBrowser(Item(model_info=lambda *a, **kw: Item(sha="a" * 40, siblings=siblings)))
    variants = browser.variants("owner/demo", "mlx")["variants"]
    assert [v["model_path"] for v in variants] == ["4bit", "8bit"]
    assert [v["quantization"] for v in variants] == ["4-bit", "8-bit"]
    assert variants[0]["bytes_total"] is None
    assert all(name.startswith("8bit/") for name in variants[1]["files"])


@pytest.mark.parametrize("missing", ["tokenizer_config.json", "tokenizer.json", "model-00002-of-00002.safetensors"])
def test_mlx_incomplete_models_are_not_selectable(missing):
    siblings = mlx_files(weights=["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
    siblings = [f for f in siblings if f.rfilename != missing]
    browser = ModelBrowser(Item(model_info=lambda *a, **kw: Item(sha="a" * 40, siblings=siblings)))
    assert not browser.variants("owner/demo", "mlx")["variants"][0]["complete"]


@pytest.mark.parametrize("index,complete", [
    ({"weight_map": {"a": "first.safetensors", "b": "second.safetensors"}}, True),
    ({"weight_map": {"a": "absent.safetensors"}}, False),
    ({"weight_map": {"a": "../first.safetensors"}}, False),
    ({"weight_map": {}}, False), ({"weight_map": []}, False), ([], False),
])
def test_mlx_index_is_pinned_and_all_referenced_shards_must_exist(tmp_path, index, complete):
    import json

    siblings = mlx_files("4bit/", ["first.safetensors", "second.safetensors", "model.safetensors.index.json"])
    def download(**kwargs):
        assert kwargs == {"repo_id": "owner/demo", "revision": "c" * 40,
                          "cache_dir": tmp_path,
                          "filename": "4bit/model.safetensors.index.json"}
        path = tmp_path / "index.json"
        path.write_text(json.dumps(index))
        return path
    browser = ModelBrowser(Item(model_info=lambda *a, **kw: Item(sha="c" * 40, siblings=siblings)), download, cache_dir=tmp_path)
    assert browser.variants("owner/demo", "mlx")["variants"][0]["complete"] is complete


def test_mlx_model_files_reject_traversal_and_format_is_validated():
    browser = ModelBrowser(Item(model_info=lambda *a, **kw: Item(sha="a" * 40, siblings=mlx_files("../"))))
    with pytest.raises(ValueError, match="Unsafe repository filename"):
        browser.variants("owner/demo", "mlx")
    with pytest.raises(ValueError, match="Model format"):
        browser.search("qwen", "invalid")
    with pytest.raises(ValueError, match="Model format"):
        browser.variants("owner/demo", "invalid")


def test_mlx_root_and_named_subdirectories_have_distinct_ids():
    siblings = mlx_files() + mlx_files("mlx/") + mlx_files("all/")
    browser = ModelBrowser(Item(model_info=lambda *a, **kw: Item(sha="a" * 40, siblings=siblings)))
    variants = browser.variants("owner/demo", "mlx")["variants"]
    assert {v["id"] for v in variants} == {".", "mlx", "all"}
