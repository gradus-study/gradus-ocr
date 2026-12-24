# MIT-licensed project file (not derived from DeepTutor sources).
"""Prompt resolution and image copying without importing Modal or contacting it."""

import ast
import hashlib
import os
from pathlib import Path
import types

import pytest

from ocr_serving import config, image_manifest


@pytest.fixture
def app_functions():
    path = image_manifest.REPO_ROOT / "ocr_serving" / "modal_app.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"_local_prompts_dir", "_build_image"}
    ]
    namespace = {
        "__file__": str(path), "Path": Path, "os": os, "hashlib": hashlib, "C": config,
        "PROMPTS_IN_IMAGE": "/root/local_prompts",
    }
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


def test_default_prompts_exist_and_match_hashes(app_functions, monkeypatch):
    monkeypatch.delenv("OCR_SERVING_PROMPTS_DIR", raising=False)
    directory = app_functions["_local_prompts_dir"]()
    assert directory == image_manifest.REPO_ROOT / "ocr_serving" / "prompts"
    for name, digest in config.PROMPT_SHA256.items():
        assert (directory / name).is_file()
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest


def test_prompt_override_keeps_hash_checks(app_functions, monkeypatch, tmp_path):
    monkeypatch.setenv("OCR_SERVING_PROMPTS_DIR", str(tmp_path))
    resolve = app_functions["_local_prompts_dir"]
    with pytest.raises(RuntimeError, match="missing or differs"):
        resolve()
    for name in config.PROMPT_SHA256:
        source = image_manifest.REPO_ROOT / "ocr_serving" / "prompts" / name
        (tmp_path / name).write_bytes(source.read_bytes())
    assert resolve() == tmp_path
    (tmp_path / "document_structured.txt").write_text("tampered")
    with pytest.raises(RuntimeError, match="missing or differs"):
        resolve()


def test_image_copies_default_prompts(app_functions, monkeypatch):
    monkeypatch.delenv("OCR_SERVING_PROMPTS_DIR", raising=False)
    copied = []

    class Image:
        def __getattr__(self, name):
            def call(*args, **kwargs):
                if name == "add_local_dir":
                    copied.append((args, kwargs))
                return self
            return call

    image = Image()
    app_functions["modal"] = types.SimpleNamespace(Image=image)
    assert app_functions["_build_image"]() is image
    assert copied == [(
        (str(image_manifest.REPO_ROOT / "ocr_serving" / "prompts"), "/root/local_prompts"),
        {"copy": True},
    )]
