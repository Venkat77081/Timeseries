"""Step 1 — file format detection.

Read the first bytes and match a signature; only fall back to the file
extension when the signature is inconclusive. Never trust the extension
alone — a mismatch between what the bytes say and what the name says is
reported back to the caller as a warning, not silently resolved.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path

# Signatures are matched in order; each entry is (bytes, format).
_XLS_SIG = b"\xd0\xcf\x11\xe0"
_ZIP_SIG = b"PK\x03\x04"
_PARQUET_SIG = b"PAR1"

_EXTENSION_FORMAT = {
    ".csv": "delimited",
    ".tsv": "delimited",
    ".txt": "delimited",
    ".xlsx": "xlsx",
    ".xlsm": "xlsx",
    ".xls": "xls",
    ".json": "json",
    ".parquet": "parquet",
    ".pq": "parquet",
}

FORMAT_LABELS = {
    "xlsx": "Excel (.xlsx)",
    "xls": "Excel 97-2003 (.xls)",
    "parquet": "Parquet",
    "json": "JSON",
    "delimited": "Delimited text",
}


@dataclass
class FormatDetection:
    format: str  # xlsx | xls | parquet | json | delimited
    label: str
    signature_hex: str
    matched_by: str  # "signature" | "extension" | "signature+contents"
    extension: str
    extension_mismatch: bool
    note: str = ""
    warnings: list[str] = field(default_factory=list)


def _looks_like_true_xlsx(path: Path) -> bool:
    """A PK\\x03\\x04 file is *some* zip — confirm it's actually an xlsx
    (has the xl/ part) rather than a generic zip, docx, etc."""
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            return any(n.startswith("xl/") for n in names)
    except zipfile.BadZipFile:
        return False


def _first_non_whitespace_char(path: Path) -> str | None:
    with open(path, "rb") as f:
        chunk = f.read(4096)
    text = chunk.decode("utf-8", errors="ignore")
    stripped = text.lstrip()
    return stripped[0] if stripped else None


def detect_format(path: str | Path, original_filename: str) -> FormatDetection:
    path = Path(path)
    extension = Path(original_filename).suffix.lower()

    with open(path, "rb") as f:
        head = f.read(8)
    signature_hex = " ".join(f"{b:02X}" for b in head)

    warnings: list[str] = []
    fmt: str
    matched_by = "signature"
    note = ""

    if head.startswith(_ZIP_SIG):
        if _looks_like_true_xlsx(path):
            fmt = "xlsx"
            matched_by = "signature+contents"
            note = "zip signature, confirmed xlsx by internal xl/ contents"
        else:
            fmt = "xlsx"
            note = "zip signature; assumed xlsx per spec (contents unconfirmed)"
    elif head.startswith(_XLS_SIG):
        fmt = "xls"
    elif head[:4] == _PARQUET_SIG:
        fmt = "parquet"
    else:
        first_char = _first_non_whitespace_char(path)
        if first_char in ("{", "["):
            fmt = "json"
        else:
            fmt = "delimited"
            matched_by = "signature (default)"

    expected_from_ext = _EXTENSION_FORMAT.get(extension)
    extension_mismatch = bool(expected_from_ext) and expected_from_ext != fmt

    if extension_mismatch:
        warnings.append(
            f"Extension says {extension or '(none)'} but the signature says "
            f"{FORMAT_LABELS[fmt]}. Using the signature."
        )

    return FormatDetection(
        format=fmt,
        label=FORMAT_LABELS[fmt],
        signature_hex=signature_hex,
        matched_by=matched_by,
        extension=extension,
        extension_mismatch=extension_mismatch,
        note=note,
        warnings=warnings,
    )
