"""Leser PDF-er (CV, sertifikater) og deler dem opp i tekstbiter.

Legg PDF-er i mappen dokumenter/, så blir de en del av kunnskapsbasen.
Telefonnumre fjernes automatisk, fordi boten er offentlig.

NB: Legg aldri inn konfidensielle dokumenter, som testresultater fra
rekrutteringsprosesser. Alt i denne mappen kan boten sitere.
"""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

from .retriever import Chunk

CHUNK_CHARS = 800  # omtrent ett avsnitt eller en CV-seksjon

# Norske telefonnumre: +47 973 55 238, 97355238, 973 55 238 o.l.
PHONE_PATTERN = re.compile(r"(\+47[\s-]?)?\b\d{3}[\s-]?\d{2}[\s-]?\d{3}\b")


def clean_text(text: str) -> str:
    text = PHONE_PATTERN.sub("[telefonnummer fjernet]", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """Del teksten ved linjeskift, så biter ikke kuttes midt i en setning."""
    parts: list[str] = []
    current = ""
    for line in text.splitlines():
        if len(current) + len(line) > max_chars and current:
            parts.append(current.strip())
            current = ""
        current += line + "\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def load_pdf_chunks(folder: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    if not folder.exists():
        return chunks
    for path in sorted(folder.glob("*.pdf")):
        try:
            reader = PdfReader(path)
        except Exception as err:
            print(f"Kunne ikke lese {path.name}: {err!r}")
            continue
        for page_no, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if len(text) < 40:  # bildesider og tomme sider
                continue
            for part_no, part in enumerate(split_text(text), start=1):
                chunks.append(
                    Chunk(source=path.name, title=f"side {page_no}, del {part_no}", text=part)
                )
    return chunks
