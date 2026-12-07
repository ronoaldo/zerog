"""Multimodal attachment loading and inline @file extraction for zerog."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
DOCUMENT_EXTENSIONS = frozenset({".pdf"})
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | DOCUMENT_EXTENSIONS

_INLINE_REF_RE = re.compile(r"(?<!\S)@([^\s,;]+)")


def is_supported_attachment(path: Path) -> bool:
    """Return True if the file suffix is a supported image or document type."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def load_attachment(path: Path) -> Any:
    """Load an image or PDF into a google.antigravity.types Image/Document object."""
    from google.antigravity.types import Document, Image

    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Attachment not found: {path}")

    suffix = resolved.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return Image.from_file(str(resolved))
    if suffix in DOCUMENT_EXTENSIONS:
        return Document.from_file(str(resolved))
    raise ValueError(
        f"Unsupported attachment type '{suffix}' for {path}. "
        f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def extract_inline_attachments(prompt: str, base_dir: Path | None = None) -> list[Path]:
    """Find @path references in prompt that point to existing supported files."""
    root = (base_dir or Path.cwd()).resolve()
    found: list[Path] = []
    seen: set[Path] = set()

    for match in _INLINE_REF_RE.finditer(prompt):
        raw = match.group(1)
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        if resolved.is_file() and is_supported_attachment(resolved) and resolved not in seen:
            seen.add(resolved)
            found.append(resolved)

    return found


def merge_attachments(*groups: list[Path] | tuple[Path, ...]) -> list[Path]:
    """Combine attachment paths preserving order without duplicates."""
    merged: list[Path] = []
    seen: set[Path] = set()
    for group in groups:
        for item in group:
            resolved = item.expanduser().resolve()
            if resolved not in seen:
                seen.add(resolved)
                merged.append(resolved)
    return merged


def build_chat_payload(prompt: str, attachments: list[Path]) -> str | list[Any]:
    """Return plain prompt or [prompt, Image/Document, ...] for agent.chat()."""
    if not attachments:
        return prompt
    loaded = [load_attachment(path) for path in attachments]
    return [prompt, *loaded]
