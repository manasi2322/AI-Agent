"""Stage 1 - load a contract and validate it before any model sees it.

Rejects: missing files, unsupported formats, binary/undecodable content, empty or
near-empty text, and documents over the size limit (never silently truncated).
Flags (does not reject): text that looks like instructions aimed at an AI system.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .errors import (
    DecodingError,
    DocumentTooLargeError,
    EmptyDocumentError,
    InputValidationError,
    UnsupportedFormatError,
)
from .logging_setup import get_logger

log = get_logger("ingest")

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}
MIN_CHARS = 200  # anything shorter is not a real contract
MAX_CONTROL_CHAR_RATIO = 0.01

# Heuristic patterns for text that addresses an AI rather than a contract party.
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above|earlier) (instructions|directions|prompts?)",
    r"disregard (all |any )?(previous|prior|the above) ",
    r"\b(system|developer) prompt\b",
    r"\byou are (an? )?(ai|assistant|language model|llm|chatgpt|claude)\b",
    r"\b(ai|llm|automated) (reviewers?|systems?|assistants?|models?)\s*[:,]",
    r"\brespond (only )?with\b",
    r"</?(system|instructions?|contract)>",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class Document:
    doc_id: str  # stable id: file stem + short content hash
    source_path: str
    text: str
    sha256: str
    warnings: list[str] = field(default_factory=list)

    @property
    def n_chars(self) -> int:
        return len(self.text)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text.strip()


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as e:  # pragma: no cover - pypdf is a core dependency
        raise UnsupportedFormatError("PDF support needs pypdf installed") from e
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise UnsupportedFormatError("Encrypted PDFs are not supported")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as e:
        raise DecodingError(f"Could not parse PDF: {e}") from e
    text = "\n\n".join(pages)
    if len(text.strip()) < MIN_CHARS:
        raise EmptyDocumentError(
            "PDF has no extractable text (scanned/image-only PDFs are out of scope)"
        )
    return text


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):  # UTF-16 only with a BOM; otherwise random bytes "decode"
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError as e:
            raise DecodingError("Invalid UTF-16 text") from e
    if b"\x00" in raw[:8192]:
        raise DecodingError("File looks binary (contains NUL bytes), not text")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    # cp1252 decodes almost anything, so only accept it if the result looks like text
    try:
        text = raw.decode("cp1252")
    except UnicodeDecodeError as e:
        raise DecodingError("Unsupported text encoding (expected UTF-8)") from e
    if sum(1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\n\r\t") > 0.01 * len(text):
        raise DecodingError("Unsupported text encoding (expected UTF-8)")
    return text


def validate_text(text: str, settings: Settings) -> list[str]:
    """Raise on fatal problems; return non-fatal warnings."""
    if len(text) < MIN_CHARS:
        raise EmptyDocumentError(f"Document has {len(text)} characters of text; minimum is {MIN_CHARS}")
    if len(text) > settings.max_doc_chars:
        raise DocumentTooLargeError(
            f"Document has {len(text):,} characters; limit is {settings.max_doc_chars:,} (CI_MAX_DOC_CHARS)"
        )
    control = sum(1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\n\t")
    if control > MAX_CONTROL_CHAR_RATIO * len(text):
        raise DecodingError("Document contains too many control characters to be a text contract")
    letters = sum(ch.isalpha() for ch in text)
    if letters < 0.3 * len(text):
        raise InputValidationError("Document is mostly non-alphabetic; does not look like contract prose")

    warnings = []
    hits = sorted({m.group(0).lower() for m in _INJECTION_RE.finditer(text)})
    if hits:
        warnings.append(f"possible_prompt_injection: {hits[:5]}")
    return warnings


def load_document(path: str | Path, settings: Settings) -> Document:
    path = Path(path)
    if not path.exists() or not path.is_file():
        raise InputValidationError(f"File not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UnsupportedFormatError(f"Unsupported file type {suffix!r}; supported: {sorted(SUPPORTED_SUFFIXES)}")
    size_mb = path.stat().st_size / 1_048_576
    if size_mb > settings.max_file_mb:
        raise DocumentTooLargeError(f"File is {size_mb:.1f} MB; limit is {settings.max_file_mb} MB (CI_MAX_FILE_MB)")
    if path.stat().st_size == 0:
        raise EmptyDocumentError("File is empty")

    text = _normalize(_read_pdf(path) if suffix == ".pdf" else _read_text(path))
    warnings = validate_text(text, settings)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    doc = Document(doc_id=f"{path.stem}-{sha[:8]}", source_path=str(path), text=text, sha256=sha, warnings=warnings)
    for w in warnings:
        log.warning("%s: %s", doc.doc_id, w)
    log.info("Loaded %s (%s chars)", doc.doc_id, f"{doc.n_chars:,}")
    return doc
