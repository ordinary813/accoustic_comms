"""Read the ordered list of (id, message) records used by --inputs-file.

Format: one record per line, `ID<TAB>MESSAGE`, no header. A line is split at
its FIRST tab; everything after it is the message, kept exactly (case,
punctuation, leading/trailing spaces). Only the line ending (LF or CRLF) is
removed. Completely empty lines are skipped.

Rules, checked with a clear error:
- the ID is non-empty, unique, and made of letters, digits, `_` and `-`
  (it ends up in file names and result tables; it is never transmitted);
- the message is non-empty and uses only printable ASCII (codes 32..126),
  because the original transmitter sends every character as 8 ASCII bits.
  A second tab inside the message is therefore rejected.
"""
import re

ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")

Record = tuple[str, str]


class InputsError(ValueError):
    pass


def validate_records(records: list[Record], source: str = "<records>") -> list[Record]:
    seen: dict[str, int] = {}
    out = []
    for n, (rid, message) in enumerate(records, 1):
        where = f"{source}, record {n}"
        if not isinstance(rid, str) or not rid:
            raise InputsError(f"{where}: empty ID")
        if not ID_PATTERN.fullmatch(rid):
            raise InputsError(f"{where}: ID {rid!r} may only contain letters, digits, '_' and '-'")
        if rid in seen:
            raise InputsError(f"{where}: duplicate ID {rid!r} (first used in record {seen[rid]})")
        seen[rid] = n
        if not isinstance(message, str) or message == "":
            raise InputsError(f"{where} ({rid}): empty message")
        bad = sorted({c for c in message if not 32 <= ord(c) <= 126})
        if bad:
            raise InputsError(f"{where} ({rid}): unsupported characters {bad!r}; only printable ASCII is allowed")
        out.append((rid, message))
    if not out:
        raise InputsError(f"{source}: no records")
    return out


def parse_inputs(text: str, source: str = "<string>") -> list[Record]:
    records = []
    if text.startswith("\ufeff"):
        text = text[1:]
    for line_no, line in enumerate(text.split("\n"), 1):
        if line.endswith("\r"):
            line = line[:-1]
        if line == "":
            continue
        if "\t" not in line:
            raise InputsError(f"{source}, line {line_no}: no tab between ID and message: {line[:40]!r}")
        rid, message = line.split("\t", 1)
        records.append((rid, message))
    return validate_records(records, source)


def read_inputs_file(path: str) -> list[Record]:
    with open(path, encoding="utf-8", newline="") as f:
        try:
            text = f.read()
        except UnicodeDecodeError as e:
            raise InputsError(f"{path}: not valid UTF-8/ASCII text ({e})")
    return parse_inputs(text, path)
