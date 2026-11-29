"""Native Git newline policy for the byte-level dirty workspace overlay."""

from __future__ import annotations

import os
import re
from typing import NamedTuple

from .rebase_workspace_git import PathAttrs

_LONE_CR = re.compile(rb"\r(?!\n)")
_LONE_LF = re.compile(rb"(?<!\r)\n")
_PRINTABLE = re.compile(rb"[\x08\t\x0c\x1b\x20-\x7e\x80-\xff]+")
_NONPRINTABLE = re.compile(rb"[\x01-\x07\x0b\x0e-\x1a\x1c-\x1f\x7f]+")


class TextPolicy(NamedTuple):
    automatic: bool
    crlf: bool

    def clean(self, raw: bytes) -> bytes:
        if b"\r\n" not in raw or (self.automatic and _binary(raw)):
            return raw
        return raw.replace(b"\r\n", b"\n")

    def checkout(self, logical: bytes) -> bytes:
        if not self.crlf or b"\n" not in logical or (self.automatic and (b"\r" in logical or _binary(logical))):
            return logical
        return _LONE_LF.sub(b"\r\n", logical)

    def keeps_legacy(self, blob: bytes) -> bool:
        return self.automatic and b"\r\n" in blob and not _binary(blob)


def _binary(data: bytes) -> bool:
    # Git's convert.c considers NULs, bare CR, and the ratio of control bytes
    # to printable bytes. A trailing DOS EOF does not count as a control byte.
    if b"\0" in data or _LONE_CR.search(data):
        return True
    controls = sum(m.end() - m.start() for m in _NONPRINTABLE.finditer(data)) - data.endswith(b"\x1a")
    if controls <= 0:
        return False
    printable = sum(m.end() - m.start() for m in _PRINTABLE.finditer(data))
    return (printable >> 7) < controls


def text_policy(attrs: PathAttrs, config: dict[str, list[str]]) -> TextPolicy | None:
    text = attrs.text if attrs.text in (b"set", b"unset", b"input", b"auto") else attrs.crlf
    if text == b"unset":
        return None
    autocrlf = config.get("core.autocrlf", ["false"])[-1].lower()
    auto_crlf = autocrlf in ("true", "yes", "on") or (autocrlf.lstrip("+-").isdigit() and int(autocrlf) != 0)
    if attrs.eol in (b"lf", b"crlf"):
        return TextPolicy(text == b"auto", attrs.eol == b"crlf")
    if text == b"input":
        return TextPolicy(False, False)
    if text in (b"set", b"auto"):
        eol = config.get("core.eol", ["native"])[-1].lower()
        return TextPolicy(
            text == b"auto",
            auto_crlf or (autocrlf != "input" and (eol == "crlf" or (eol != "lf" and os.linesep == "\r\n"))),
        )
    if auto_crlf or autocrlf == "input":
        return TextPolicy(True, auto_crlf)
    return None
