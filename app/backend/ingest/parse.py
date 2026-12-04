"""Step 2 — encoding/delimiter/header detection for delimited text.
Step 3 — read the file into a dataframe with a format-specific reader.
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import chardet
import pandas as pd

SAMPLE_BYTES = 100_000
HEADER_SCAN_LINES = 25
CANDIDATE_DELIMITERS = [",", ";", "\t", "|"]


@dataclass
class EncodingGuess:
    encoding: str
    confidence: float


@dataclass
class DelimiterGuess:
    delimiter: str
    label: str
    method: str  # "sniffer" | "default"
    ambiguous_with: str | None = None


@dataclass
class HeaderGuess:
    header_row: int  # 0-based index of the header line within the raw file
    junk_rows: int


@dataclass
class RawPreview:
    lines: list[str]  # first N raw lines, for display


_DELIM_LABELS = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}


def detect_encoding(path: str | Path) -> EncodingGuess:
    with open(path, "rb") as f:
        sample = f.read(SAMPLE_BYTES)
    result = chardet.detect(sample)
    encoding = (result.get("encoding") or "utf-8").lower()
    confidence = round(result.get("confidence") or 0.0, 2)
    # Normalize common aliases to what pandas/python expect.
    if encoding in ("ascii",):
        encoding = "utf-8"  # ascii is a strict subset; utf-8 reads it fine
        confidence = max(confidence, 0.99)
    if not encoding:
        encoding = "utf-8"
        confidence = 0.5
    return EncodingGuess(encoding=encoding, confidence=confidence)


def sniff_delimiter(sample_text: str) -> DelimiterGuess:
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters="".join(CANDIDATE_DELIMITERS))
        delim = dialect.delimiter
        # Check whether a second candidate is nearly as plausible, so the UI
        # can surface "delimiter unclear" instead of a false-confident pick.
        counts = {d: sample_text.count(d) for d in CANDIDATE_DELIMITERS}
        counts.pop(delim, None)
        runner_up = max(counts, key=counts.get) if counts else None
        ambiguous_with = None
        if runner_up and counts[runner_up] > 0:
            best_count = sample_text.count(delim)
            if best_count and abs(counts[runner_up] - best_count) / best_count < 0.15:
                ambiguous_with = runner_up
        return DelimiterGuess(
            delimiter=delim,
            label=_DELIM_LABELS.get(delim, delim),
            method="sniffer",
            ambiguous_with=ambiguous_with,
        )
    except csv.Error:
        return DelimiterGuess(delimiter=",", label="comma", method="default")


def header_guess_from_rows(rows: list[list[str]]) -> HeaderGuess:
    """Some exports have 2-5 junk rows above the real header (title lines,
    export timestamps, blank separators). Find the first row whose field
    count matches the count the data rows settle into. Shared by both the
    delimited-text path and the Excel path — a junk row above the header
    is just as common in spreadsheet exports.

    Counts the TOTAL number of split fields per row, not how many are
    non-empty: a data row with a missing value still has a field there
    (an empty string, but the delimiter is present), so it has the same
    field count as a fully-populated row. A junk row (a title line, a
    blank separator) has no delimiters at all and so splits into far
    fewer fields — that's the actual structural signal, and counting
    non-empty cells instead would confuse an early row's missing values
    with a junk row, misdetecting the header on any file where the first
    few data rows happen to have a blank cell."""
    if not rows:
        return HeaderGuess(header_row=0, junk_rows=0)

    field_counts = [len(row) for row in rows]

    # Mode of field counts among the back half of the sample — that's where
    # real data rows dominate even if there are a few junk rows up top.
    tail = field_counts[max(0, len(field_counts) // 3):]
    if not tail:
        tail = field_counts
    mode = max(set(tail), key=tail.count)

    for i, count in enumerate(field_counts):
        if count == mode and mode > 1:
            return HeaderGuess(header_row=i, junk_rows=i)
    return HeaderGuess(header_row=0, junk_rows=0)


def detect_header_row(raw_lines: list[str], delimiter: str) -> HeaderGuess:
    rows: list[list[str]] = []
    for line in raw_lines:
        try:
            rows.append(next(csv.reader([line], delimiter=delimiter)))
        except csv.Error:
            rows.append([line])
    return header_guess_from_rows(rows)


def detect_header_row_excel(path: str | Path, sheet_name: str, n_rows: int = 15) -> HeaderGuess:
    raw = pd.read_excel(path, sheet_name=sheet_name, header=None, dtype=str, nrows=n_rows)
    rows = raw.fillna("").astype(str).values.tolist()
    return header_guess_from_rows(rows)


def read_raw_preview(path: str | Path, encoding: str, n_lines: int = 8) -> RawPreview:
    lines: list[str] = []
    try:
        with open(path, "r", encoding=encoding, errors="replace") as f:
            for _ in range(n_lines):
                line = f.readline()
                if not line:
                    break
                lines.append(line.rstrip("\n\r"))
    except LookupError:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for _ in range(n_lines):
                line = f.readline()
                if not line:
                    break
                lines.append(line.rstrip("\n\r"))
    return RawPreview(lines=lines)


@dataclass
class ParsedResult:
    df: pd.DataFrame
    sheet_names: list[str] = field(default_factory=list)
    sheet_row_counts: dict[str, int] = field(default_factory=dict)
    chosen_sheet: str | None = None
    warnings: list[str] = field(default_factory=list)


def _flatten_json(data) -> pd.DataFrame:
    if isinstance(data, list):
        return pd.json_normalize(data)
    if isinstance(data, dict):
        # common export shape: {"data": [...]} / {"rows": [...]} / {"records": [...]}
        for key in ("data", "rows", "records", "results", "items"):
            if isinstance(data.get(key), list):
                return pd.json_normalize(data[key])
        return pd.json_normalize([data])
    raise ValueError("JSON root is neither an object nor an array")


def read_dataframe(
    path: str | Path,
    fmt: str,
    *,
    encoding: str = "utf-8",
    delimiter: str = ",",
    header_row: int = 0,
    sheet_name: str | None = None,
) -> ParsedResult:
    path = Path(path)
    warnings: list[str] = []

    if fmt == "delimited":
        # The default C engine is dramatically faster than engine="python"
        # (tens of seconds vs. ~1s at a few hundred thousand rows) and
        # fully supports everything used here — single-character
        # delimiters, encoding_errors, and on_bad_lines — so there's no
        # reason to pay the slow engine's cost on every parse.
        df = pd.read_csv(
            path,
            sep=delimiter,
            encoding=encoding,
            encoding_errors="replace",
            skiprows=header_row,
            dtype=str,
            on_bad_lines="skip",
        )
        return ParsedResult(df=df, warnings=warnings)

    if fmt in ("xlsx", "xls"):
        engine = "openpyxl" if fmt == "xlsx" else None
        xl = pd.ExcelFile(path, engine=engine)
        sheet_row_counts: dict[str, int] = {}
        for name in xl.sheet_names:
            try:
                probe = xl.parse(name, header=header_row, dtype=str)
                sheet_row_counts[name] = len(probe)
            except Exception:
                sheet_row_counts[name] = 0
        if sheet_name and sheet_name in sheet_row_counts:
            chosen = sheet_name
        else:
            chosen = max(sheet_row_counts, key=sheet_row_counts.get) if sheet_row_counts else xl.sheet_names[0]
        df = xl.parse(chosen, header=header_row, dtype=str)
        return ParsedResult(
            df=df,
            sheet_names=xl.sheet_names,
            sheet_row_counts=sheet_row_counts,
            chosen_sheet=chosen,
            warnings=warnings,
        )

    if fmt == "json":
        with open(path, "r", encoding=encoding, errors="replace") as f:
            data = json.load(f)
        df = _flatten_json(data)
        df = df.astype(str)
        return ParsedResult(df=df, warnings=warnings)

    if fmt == "parquet":
        df = pd.read_parquet(path)
        return ParsedResult(df=df, warnings=warnings)

    raise ValueError(f"Unsupported format: {fmt}")
