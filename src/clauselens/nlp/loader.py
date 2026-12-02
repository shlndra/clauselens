"""Document text loader supporting TXT, MD, DOCX, and optional PDF."""

from __future__ import annotations

import io
from pathlib import Path


def load_text_from_path(path: Path) -> str:
    """Read text from a supported document path (.txt, .md, .docx, .pdf)."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".text", ".markdown"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".docx":
        try:
            import docx  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("python-docx is required to read .docx files.") from exc
        document = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PDF support requires 'pypdf'. Install with `pip install pypdf` or upload TXT/MD/DOCX."
            ) from exc
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p)

    raise ValueError(f"Unsupported file format '{suffix}'. Supported: .txt, .md, .docx, .pdf")


def load_text_from_bytes(filename: str, payload: bytes) -> str:
    """Read text from uploaded file bytes (used by Streamlit UI)."""
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".text", ".markdown", ""}:
        return payload.decode("utf-8", errors="replace")

    if suffix == ".docx":
        try:
            import docx  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("python-docx is required to read .docx files.") from exc
        document = docx.Document(io.BytesIO(payload))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PDF support requires 'pypdf'. Install with `pip install pypdf` or upload TXT/MD/DOCX."
            ) from exc
        reader = PdfReader(io.BytesIO(payload))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p)

    raise ValueError(f"Unsupported file format '{suffix}'. Supported: .txt, .md, .docx, .pdf")
