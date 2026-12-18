"""Plain text from a filing's HTML (EDGAR 10-K primary documents, usually inline XBRL).

Uses the standard library's `html.parser`, so no parsing dependency. The text keeps the
document's line structure, which the chunker relies on to find "Item 1A." headings at the start
of a line:

- block elements (div, p, tr, li, headings, br, ...) start a new line;
- table cells in a row are joined by spaces, one row per line;
- inline elements (span, font, b, ix:nonFraction, ...) run together, so "Item 1A." split across
  spans stays one heading;
- hidden content is dropped: <head>, <script>, <style>, the inline-XBRL header (<ix:header>,
  machine-readable facts) and anything styled display:none.

HTML has no pages; the text of the whole document is returned as one string.
"""

import re
from html.parser import HTMLParser

_BLOCK = frozenset(
    {
        "address", "article", "blockquote", "br", "caption", "center", "dd", "div", "dl", "dt",
        "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "ol", "p", "pre",
        "section", "table", "tbody", "tfoot", "thead", "tr", "ul",
    }
)  # fmt: skip
_CELL = frozenset({"td", "th"})
_SKIP = frozenset({"head", "script", "style", "noscript", "template", "ix:header"})
_VOID = frozenset({"br", "hr", "img", "input", "meta", "link", "col", "area", "base", "wbr"})
_ANY_SPACE = re.compile(r"\s+")
_HIDDEN = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_SPACES = re.compile(r"[^\S\n]+")  # any whitespace but a newline, NBSP included
_ZERO_WIDTH = re.compile("[\u200b\ufeff]")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_tag: str | None = None  # the element whose subtree is being skipped
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_tag is not None:
            if tag == self._skip_tag and tag not in _VOID:
                self._skip_depth += 1
            return
        style = dict(attrs).get("style") or ""
        if tag in _SKIP or (tag not in _VOID and _HIDDEN.search(style)):
            self._skip_tag, self._skip_depth = tag, 1
            return
        if tag in _BLOCK:
            self.parts.append("\n")
        elif tag in _CELL:
            self.parts.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_tag is None and tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_tag is not None:
            if tag == self._skip_tag:
                self._skip_depth -= 1
                if self._skip_depth == 0:
                    self._skip_tag = None
            return
        if tag in _BLOCK:
            self.parts.append("\n")
        elif tag in _CELL:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_tag is None:
            # HTML whitespace (including source line breaks) is a single space.
            self.parts.append(_ANY_SPACE.sub(" ", data))


def html_to_text(html: str) -> str:
    """Visible text of `html`, one block or table row per line, blank lines removed."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    text = _ZERO_WIDTH.sub("", "".join(parser.parts))
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def decode_html(data: bytes) -> str:
    """EDGAR documents are mostly UTF-8 or ASCII; older ones are often Windows-1252."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")
