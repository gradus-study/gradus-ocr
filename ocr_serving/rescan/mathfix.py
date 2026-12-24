"""Restore LaTeX commands eaten by JSON escapes (MIT-licensed project file).

The model often writes single-escaped LaTeX (``\\nu``, ``\\theta``, ``\\frac``) inside the JSON answer.
``\\n \\t \\f \\b \\r`` are valid JSON escapes, so strict parsing silently turns them into a control
character followed by the rest of the word (``\\neq`` -> NEWLINE + ``eq``). Inside math segments only
(``$..$ $$..$$ \\(..\\) \\[..\\]``) a control character followed by a letter run that completes a KNOWN
LaTeX command is turned back into the backslash command. Nothing else is touched.
"""

from __future__ import annotations

import re

#: math segments: $$..$$, $..$ (inline: no sentence-like text, no CJK; a newline only before a letter),
#: \(..\), \[..\]. An escaped dollar (\$) never delimits.
_SEGMENT = re.compile(
    r"(?<!\\)\$\$.*?(?<!\\)\$\$"
    r"|(?<![\\$])\$(?!\$)(?:[^$\n]|\n(?=[A-Za-z]))+?(?<![\\$])\$(?!\$)"
    r"|\\\(.*?\\\)|\\\[.*?\\\]",
    re.S,
)
_CJK = re.compile(r"[\u3400-\u9fff\u3000-\u303f\uff00-\uffef]")
_SENTENCE = re.compile(r"\w[.!?;]\s+\S")
_CANDIDATE = re.compile(r"([\t\f\x08\r\n])([A-Za-z]+)")
_LETTER = {"\t": "t", "\f": "f", "\x08": "b", "\r": "r", "\n": "n"}
#: after these the newline is a genuine line break of the model's own layout, not an eaten command.
_LINE_START = re.compile(
    r"(?:\\\\|\\begin\{[^}]*\}(?:\{[^}]*\}|\[[^\]]*\])*|\\hline|\\\[|\\end\{[^}]*\})\s*$"
)
#: ambiguous with a real line starting with a variable (e, u, i) or a word: only restored when the
#: segment has no other newline that is layout.
SHORT_NEWLINE = frozenset({"ne", "ni", "nu", "not", "neg"})
#: categories whose content is code or markup, never prose with math.
SKIP_CATEGORIES = frozenset({"code", "table", "algorithm"})

COMMANDS = {
    "t": frozenset("""t theta tau times text textbf textit textrm textsf texttt textnormal textsc tilde to top triangle
        tan tanh tag tbinom thinspace therefore thicksim thickapprox triangleq triangleleft triangleright
        trianglelefteq trianglerighteq tiny textstyle tfrac textcolor textup textsuperscript textsubscript textcircled
        tt triangledown twoheadrightarrow twoheadleftarrow thickspace thinspace tilde""".split()),
    "f": frozenset("frac forall flat fbox framebox footnotesize fallingdotseq fcolorbox frown".split()),
    "b": frozenset("""beta bar begin big bigg bigl bigr biggl biggr bigcup bigcap bigoplus bigotimes bigvee bigwedge
        bigodot biguplus bigsqcup bigstar bigtriangleup bigtriangledown boldsymbol bf bmod bmatrix binom bullet bot
        bowtie box blacksquare backslash backsim backepsilon because between beth bbox bm bbb bcancel
        breve boxed boxtimes boxplus boxminus boxdot bigcirc bigtriangleleft bigtriangleright""".split()),
    "r": frozenset("""rho right rightarrow rightharpoonup rightharpoondown rightleftarrows rightrightarrows
        rightsquigarrow rightleftharpoons rightarrowtail rangle rbrace rbrack rfloor rceil rVert rvert rm rule raisebox rotatebox renewcommand
        require ref relax rlap restriction rightthreetimes""".split()),
    "n": frozenset("""ne neq nu ni nabla neg not notin nolimits nonumber newline newcommand nmid nleq ngeq nless ngtr
        nleftarrow nrightarrow nLeftarrow nRightarrow nleftrightarrow nparallel nsim ncong nsubseteq nsupseteq nvdash
        nVdash nLeftrightarrow ntriangleleft ntriangleright ntrianglelefteq ntrianglerighteq nleqslant ngeqslant notag nexists nearrow nwarrow natural normalsize nobreak noindent nsupset nsubset nprec nsucc
        nshortmid nshortparallel nVDash nvDash""".split()),
}


def _layout_newline_at(segment: str) -> int:
    """Index of a genuine newline right after the opening ``$$`` / ``\\[`` of a display segment written as
    ``$$ NEWLINE body NEWLINE $$`` (the model's multi-line style), else -1."""
    for opener, closer in (("$$", "$$"), ("\\[", "\\]")):
        if segment.startswith(opener + "\n") and re.search(r"\n\s*" + re.escape(closer) + r"$", segment):
            return len(opener)
    return -1


def _is_candidate(segment: str, pos: int) -> bool:
    """Newline at ``pos`` followed by letters that spell a known ``\\n...`` command."""
    m = _CANDIDATE.match(segment, pos)
    return bool(m) and m.group(1) == "\n" and ("n" + m.group(2)) in COMMANDS["n"]


def _restore_segment(segment: str) -> tuple[str, int]:
    count = 0
    layout_at = _layout_newline_at(segment)
    # a newline that is not itself a candidate command is layout; the segment then uses newlines as layout
    layout_style = any(not _is_candidate(segment, i) for i, c in enumerate(segment) if c == "\n")

    def repl(m: re.Match) -> str:
        nonlocal count
        ch, letters = m.group(1), m.group(2)
        letter = _LETTER[ch]
        word = letter + letters
        if word not in COMMANDS[letter]:
            return m.group(0)
        if ch == "\n":
            if m.start() == layout_at:
                return m.group(0)  # "$$\n e^x ... \n$$": the newline is layout and `e` is a variable
            if _LINE_START.search(segment[:m.start()]):
                return m.group(0)  # after a `\\` row break / \begin{..}: genuine layout
            if layout_style and word in SHORT_NEWLINE:
                return m.group(0)  # short word in a segment that uses newlines as layout: a variable/word
        count += 1
        return "\\" + word

    return _CANDIDATE.sub(repl, segment), count


def restore_math_escapes(text: str) -> tuple[str, int]:
    """``(text with eaten LaTeX commands restored, number of restorations)``."""
    if not text or not any(c in text for c in "\t\f\x08\r\n"):
        return text, 0
    total = 0

    def seg(m: re.Match) -> str:
        nonlocal total
        body = m.group(0)
        if not body.startswith("$$") and body.startswith("$") and (_CJK.search(body) or _SENTENCE.search(body)):
            return body  # "$3 ... $": currency / prose, not math
        out, n = _restore_segment(body)
        total += n
        return out

    return _SEGMENT.sub(seg, text), total
