"""Repository hygiene rules: licences and notices, ignored files, no secrets committed."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

OCR_ROOT = Path(__file__).resolve().parents[3]  # repository root


def test_licence_mit_present():
    text = (OCR_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text


def test_third_party_notice_names_components_and_licences():
    text = (OCR_ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")
    for needle in ("MinerU", "vLLM", "OvisOCR3", "DeepTutor", "PyMuPDF", "AGPL-3.0", "MIT", "Apache-2.0"):
        assert needle in text, needle


def test_gitignore_covers_outputs_env_files_and_pycache():
    lines = {line.strip() for line in (OCR_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    for token in ("outputs/", ".env", "__pycache__/"):
        assert token in lines, token
    assert ("*.env" in lines) or (".env.*" in lines)



SECRET_PATTERNS = [re.compile(p) for p in (
    r"ak-[A-Za-z0-9]{12,}",
    r"\bas-[A-Za-z0-9]{12,}",
    r"hf_[A-Za-z0-9]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
)]
#: MODAL token assignments: never exempt
MODAL_ASSIGNMENT = re.compile(r"MODAL_TOKEN_(?:ID|SECRET)\s*=\s*\S+")
#: env assignments whose value may be an exact placeholder (help text in rescan/cli.py)
PLACEHOLDER_ALLOWED_ASSIGNMENT = re.compile(r"(PADDLE_OCR_TOKEN|MINERU_API_KEY)\s*=\s*(\S+)")
#: the only exempt value forms: a bare `...`; `<NAME>` with letters, `_` or `-` only; `$VAR`; `${VAR}`
PLACEHOLDER_FORMS = re.compile(r"^(?:\.\.\.|<[A-Za-z_-]+>|\$[A-Za-z_][A-Za-z0-9_]*|\$\{[A-Za-z_][A-Za-z0-9_]*\})$")
FORBIDDEN_NAMES = (".env", "modal.toml", "auth.json")
FORBIDDEN_SUFFIXES = (".env", ".pem", ".key")


def _secret_hits(text: str) -> list[str]:
    """Secret-like matches in a text. Only an exact placeholder value of a PADDLE/MinerU assignment is exempt."""
    hits = [p.pattern for p in SECRET_PATTERNS if p.search(text)]
    hits += [m.group(0) for m in MODAL_ASSIGNMENT.finditer(text)]
    hits += [m.group(0) for m in PLACEHOLDER_ALLOWED_ASSIGNMENT.finditer(text)
             if not PLACEHOLDER_FORMS.match(m.group(2))]
    return hits


def test_no_secrets_or_env_files_in_repo():
    files = [p for p in OCR_ROOT.rglob("*") if p.is_file() and ".git" not in p.parts
             and "__pycache__" not in p.parts]
    for path in files:
        name = path.name
        assert name not in FORBIDDEN_NAMES and not name.startswith(".env"), f"forbidden file {name}"
        assert not name.endswith(FORBIDDEN_SUFFIXES), name
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits = _secret_hits(text)
        assert not hits, f"secret-like text in {path.relative_to(OCR_ROOT)}: {hits}"


def _assign(name: str, value: str) -> str:
    # built at run time so that this file never contains an assignment-shaped literal itself
    return name + "=" + value


@pytest.mark.parametrize("value", ["...", "<your-key>", "$MINERU_KEY", "${MINERU_KEY}"],
                         ids=["bare-dots", "angle-name", "dollar-var", "dollar-brace-var"])
@pytest.mark.parametrize("name", ["MINERU_API_KEY", "PADDLE_OCR_TOKEN"])
def test_positive_placeholder_forms_are_exempt(name, value):
    assert _secret_hits(_assign(name, value)) == []


@pytest.mark.parametrize("value", [
    "...abc123def456",          # bare dots followed by more text: not the bare form
    "<sk-abc123>",              # angle brackets with digits: a secret lookalike
    "<sk-abc123…>",        # the same with an ellipsis: still flagged
    "<...>",                    # dots inside angle brackets: not the `<NAME>` form (letters, _, - only)
    "$1ABC",                    # $ followed by a digit: not a variable name
    "${VAR",                    # unclosed brace
], ids=["dots-plus-text", "angle-digits", "angle-digits-ellipsis", "angle-dots", "dollar-digit", "unclosed-brace"])
@pytest.mark.parametrize("name", ["MINERU_API_KEY", "PADDLE_OCR_TOKEN"])
def test_negative_placeholder_lookalikes_are_flagged(name, value):
    assert _secret_hits(_assign(name, value)) != []


def test_modal_token_is_never_exempt():
    assert _secret_hits(_assign("MODAL_TOKEN_ID", "...")) != []

