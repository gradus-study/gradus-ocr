"""Deterministic LaTeX normalization for structured-OCR output (no LLM).

Rules (``normalize_latex(text, rules)``; ``rules=None`` enables all):

``spaced_words``  merge letter-spaced words inside ``\\operatorname``,
                  ``\\mathrm``, ``\\text`` and ``\\textrm`` groups. Only runs of
                  three or more single alphabetic tokens are merged, so
                  ``\\text{a b}`` is untouched. Limit: when OCR drops every word
                  gap, ``d i m r a n g e`` merges to ``dimrange``; only explicit
                  gaps (``~``, ``\\ ``, ``\\,``, ``\\;``, ``\\:``, ``\\quad``, two
                  or more spaces) separate words.
``edge_spacing``  drop purely decorative ``\\,`` ``\\;`` ``\\!`` ``\\quad`` at
                  the start and end of a formula.
``matrix_suspect``  report only: ``\\binom`` and single-column matrices.
``bare_latex``    REPORT ONLY: count suspected undelimited LaTeX in prose
                  (the text is never rewritten). Skips ``$..$``, ``\\(..\\)``,
                  ``\\[..\\]``, ``\\begin..\\end``, texts with an odd number of
                  unescaped ``$`` and segments over 2000 characters.
``unbalanced``    report only: unpaired braces, ``\\left``/``\\right``,
                  ``\\begin``/``\\end`` or an odd number of ``$``.
"""

from __future__ import annotations

import re

# Bump when any rule changes output; adapters fold it into their cache version.
NORMALIZER_VERSION = "1"

ALL_RULES = frozenset(
    {"spaced_words", "edge_spacing", "matrix_suspect", "bare_latex", "unbalanced"}
)


class LatexNormalizer:
    """Apply the selected deterministic rules and count their hits."""

    VERSION = NORMALIZER_VERSION

    _FONT_GROUP = re.compile(
        r"(\\(?:operatorname\*?|mathrm|textrm|text))\{([^{}]*)\}"
    )
    _WORD_GAP = re.compile(r"(?:\s*(?:~|\\[ ,;:]|\\quad(?![A-Za-z]))\s*|\s{2,})+")
    _EDGE_COUNT = re.compile(r"\\(?:[,;!]|quad(?![A-Za-z]))")
    _MATRIX_ENV = re.compile(
        r"\\begin\{(?P<env>[pb]matrix)\}(?P<body>.*?)\\end\{(?P=env)\}", re.S
    )
    _PROTECTED = re.compile(
        r"\$\$.*?\$\$|(?<!\\)\$(?:\\.|[^$\\])+?\$"
        r"|\\\(.*?\\\)|\\\[.*?\\\]"
        r"|\\begin\{[^{}]*\}.*?\\end\{[^{}]*\}",
        re.S,
    )
    _SUSPECT = re.compile(
        r"(?<!\\)\\[A-Za-z]+|(?<![A-Za-z0-9])[A-Za-z0-9][\^_]\{"
    )
    MAX_BARE_SEGMENT = 2000
    MAX_BARE_TEXT = 20000

    # ------------------------------------------------------------ spaced_words

    def _merge_group(self, match: re.Match[str]) -> tuple[str, int]:
        command, inner = match.group(1), match.group(2)
        pieces = self._WORD_GAP.split(inner)
        merged: list[str] = []
        count = 0
        for piece in pieces:
            tokens = piece.split()
            if len(tokens) >= 3 and all(
                len(token) == 1 and token.isalpha() for token in tokens
            ):
                merged.append("".join(tokens))
                count += 1
            else:
                merged.append(piece.strip())
        if not count:
            return match.group(0), 0
        return f"{command}{{{' '.join(piece for piece in merged if piece)}}}", count

    def spaced_words(self, text: str) -> tuple[str, int]:
        total = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal total
            value, count = self._merge_group(match)
            total += count
            return value

        return self._FONT_GROUP.sub(replace, text), total

    # ------------------------------------------------------------ edge_spacing

    @staticmethod
    def _edge_item_at(text: str, start: int) -> int:
        """Length of the decorative item starting at ``start`` (0 if none)."""
        char = text[start]
        if char.isspace():
            return 1
        if char != "\\" or (start > 0 and text[start - 1] == "\\"):
            return 0
        if start + 1 < len(text) and text[start + 1] in ",;!":
            return 2
        if text.startswith("quad", start + 1) and not text[start + 5 : start + 6].isalpha():
            return 5
        return 0

    @classmethod
    def _edge_item_ending_at(cls, text: str, end: int) -> int:
        """Length of the decorative item ending just before ``end`` (0 if none)."""
        if text[end - 1].isspace():
            return 1
        for length in (2, 5):
            start = end - length
            if start >= 0 and cls._edge_item_at(text, start) == length:
                return length
        return 0

    def edge_spacing(self, text: str) -> tuple[str, int]:
        """Strip decorative spacing macros at both ends in linear time."""
        start = 0
        while start < len(text) and (step := self._edge_item_at(text, start)):
            start += step
        end = len(text)
        while end > start and (step := self._edge_item_ending_at(text, end)):
            end -= step
        removed = text[:start] + text[end:]
        count = len(self._EDGE_COUNT.findall(removed))
        if not count:
            return text, 0
        return text[start:end], count

    # ----------------------------------------------------------- report rules

    def matrix_suspect(self, text: str) -> int:
        count = len(re.findall(r"\\binom\b", text))
        for match in self._MATRIX_ENV.finditer(text):
            body = match.group("body")
            if "\\\\" in body and "&" not in body:
                count += 1
        return count

    @staticmethod
    def unbalanced(text: str) -> int:
        issues = 0
        opens = len(re.findall(r"(?<!\\)\{", text))
        closes = len(re.findall(r"(?<!\\)\}", text))
        if opens != closes:
            issues += 1
        if len(re.findall(r"\\left(?![A-Za-z])", text)) != len(
            re.findall(r"\\right(?![A-Za-z])", text)
        ):
            issues += 1
        if len(re.findall(r"\\begin\{", text)) != len(re.findall(r"\\end\{", text)):
            issues += 1
        if len(re.findall(r"(?<!\\)\$", text)) % 2:
            issues += 1
        return issues

    # -------------------------------------------------------------- bare_latex

    def bare_latex(self, text: str) -> int:
        """Count suspected bare LaTeX in prose (never rewrites the text).

        Linear: protected regions are removed first, then single-token
        patterns are counted, so there is no backtracking blow-up.
        """
        if len(text) > self.MAX_BARE_TEXT or len(re.findall(r"(?<!\\)\$", text)) % 2:
            return 0
        outside = self._PROTECTED.sub(" ", text)
        if "<" in outside:  # HTML (tables): leave alone
            return 0
        count = 0
        for segment in re.split(r"\n+", outside):
            if len(segment) > self.MAX_BARE_SEGMENT:
                continue
            count += len(self._SUSPECT.findall(segment))
        return count

    # ------------------------------------------------------------------ entry

    def normalize(
        self,
        text: str,
        rules: set[str] | None = None,
    ) -> tuple[str, dict[str, int]]:
        active = ALL_RULES if rules is None else frozenset(rules)
        value = str(text)
        hits: dict[str, int] = {}

        def record(name: str, count: int) -> None:
            if count:
                hits[name] = count

        if "spaced_words" in active:
            value, count = self.spaced_words(value)
            record("spaced_words", count)
        if "edge_spacing" in active:
            value, count = self.edge_spacing(value)
            record("edge_spacing", count)
        if "bare_latex" in active:
            record("bare_latex", self.bare_latex(value))
        if "matrix_suspect" in active:
            record("matrix_suspect", self.matrix_suspect(value))
        if "unbalanced" in active:
            record("unbalanced", self.unbalanced(value))
        return value, hits


def normalize_latex(
    text: str,
    rules: set[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """Return normalized text and per-rule hit counts (only rules that hit)."""
    return LatexNormalizer().normalize(text, rules)


__all__ = ["ALL_RULES", "NORMALIZER_VERSION", "LatexNormalizer", "normalize_latex"]
