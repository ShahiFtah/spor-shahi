"""Henter de mest relevante tekstbitene fra kunnskapsbasen (R-en i RAG).

Fremgangsmåte:
1. Les alle .md-filer i kunnskap/ og del dem opp ved overskrifter (## ...).
   Hver seksjon blir en "chunk" som husker filnavn og overskrift.
2. Gjør hver chunk om til en TF-IDF-vektor. Vi bruker bokstav-n-gram
   (3-5 tegn) i stedet for hele ord, slik at "prosjekt", "prosjekter" og
   "project" likner på hverandre. Det hjelper med norske sammensatte ord
   og spørsmål på engelsk.
3. Ved et spørsmål gjøres spørsmålet om til en vektor på samme måte, og vi
   rangerer chunkene etter cosinuslikhet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class Chunk:
    source: str   # filnavn, f.eks. "03_erfaring.md"
    title: str    # overskrift, f.eks. "Bedriftsrådgiver ... DNB"
    text: str     # selve innholdet

    @property
    def label(self) -> str:
        return f"{self.source} › {self.title}"


def split_markdown(text: str, source: str) -> list[Chunk]:
    """Del én markdown-fil opp i chunks, én per ##-seksjon.

    Teksten under #-hovedoverskriften (før første ##) blir egen chunk
    hvis den ikke er tom.
    """
    doc_title = source
    chunks: list[Chunk] = []
    current_title: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            title = current_title or doc_title
            chunks.append(Chunk(source=source, title=title, text=body))

    for line in text.splitlines():
        if line.startswith("# "):
            doc_title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            buffer = []
            current_title = line[3:].strip()
        else:
            buffer.append(line)
    flush()
    return chunks


def load_chunks(folder: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        chunks.extend(split_markdown(path.read_text(encoding="utf-8"), path.name))
    if not chunks:
        raise FileNotFoundError(f"Fant ingen markdown-filer i {folder}")
    return chunks


# Vanlige småord på norsk og engelsk. De sier lite om innholdet, men ville
# ellers gitt falske treff (f.eks. "Hva" i spørsmålet mot overskriften
# "Hva ser Shahi etter?").
STOPWORDS = set(
    """
    hva hvem hvor hvordan hvilke hvilken hvorfor når han ham hans hun det den
    de du jeg er var har hadde i på om til fra med for og eller som av en et
    ei kan vil skal noe noen meg seg sin sitt sine at så ikke også fortell
    shahi ftah ayad god flink bra hjelp
    what who where how which why when he him his she it they you i is was
    has have had in on at about to from with for and or as of a an the can
    will do did does tell me any good great
    """.split()
)


def _normalize(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    return " ".join(w for w in words if w not in STOPWORDS)


RRF_K = 60  # standardverdi i Reciprocal Rank Fusion
# Under denne cosinuslikheten regnes et treff som urelatert. Verdien passer for
# paraphrase-multilingual-MiniLM: relaterte tekster ligger ofte på 0,4-0,8.
MIN_SEMANTIC_SCORE = 0.35


class Retriever:
    """Hybrid søk: TF-IDF (like ord) + embeddings (lik betydning).

    De to søkene rangerer tekstbitene hver for seg. Rangeringene slås sammen
    med Reciprocal Rank Fusion (RRF): hver bit får 1 / (60 + plassering) fra
    hvert søk, og poengene legges sammen. En bit som havner høyt i begge
    søkene vinner. RRF bruker bare plasseringene, så vi slipper å finne ut
    hvordan TF-IDF-skår og cosinuslikhet skal veies mot hverandre.

    Uten embedder (embedder=None) brukes bare TF-IDF.
    """

    def __init__(self, chunks: list[Chunk], embedder=None):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), preprocessor=_normalize
        )
        # Overskriften tas med to ganger så den veier litt tyngre.
        docs = [f"{c.title} {c.title} {c.text}" for c in chunks]
        self.matrix = self.vectorizer.fit_transform(docs)

        self.embedder = embedder
        self.embeddings = (
            embedder([f"{c.title}. {c.text}" for c in chunks]) if embedder else None
        )

    @property
    def mode(self) -> str:
        return "hybrid (TF-IDF + embeddings)" if self.embedder else "TF-IDF"

    @classmethod
    def from_folder(
        cls, folder: Path, pdf_folder: Path | None = None, embedder=None
    ) -> "Retriever":
        chunks = load_chunks(folder)
        if pdf_folder is not None:
            from .documents import load_pdf_chunks  # unngår sirkulær import

            chunks += load_pdf_chunks(pdf_folder)
        return cls(chunks, embedder=embedder)

    def _tfidf_scores(self, query: str) -> np.ndarray:
        query_vec = self.vectorizer.transform([query])
        return cosine_similarity(query_vec, self.matrix)[0]

    def _semantic_scores(self, query: str) -> np.ndarray:
        query_vec = self.embedder([query])[0]
        return self.embeddings @ query_vec

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Returner de k mest relevante chunkene med skår."""
        if not query.strip():
            return []
        tfidf = self._tfidf_scores(query)
        if self.embedder is None:
            ranked = tfidf.argsort()[::-1][:k]
            return [(self.chunks[i], float(tfidf[i])) for i in ranked]

        semantic = self._semantic_scores(query)
        fused = np.zeros(len(self.chunks))
        for scores in (tfidf, semantic):
            ranks = scores.argsort()[::-1]  # indeks for beste, nest beste ...
            for position, i in enumerate(ranks):
                fused[i] += 1.0 / (RRF_K + position + 1)
        ranked = fused.argsort()[::-1][:k]
        return [(self.chunks[i], float(fused[i])) for i in ranked]

    def context_for(
        self, query: str, k: int = 5, pinned_source: str | None = "01_profil.md"
    ) -> list[Chunk]:
        """Chunkene som sendes til modellen: profilen + de k beste treffene.

        Profilen er alltid med som fast grunnkontekst, så modellen alltid har
        det viktigste om Shahi, selv om søket skulle bomme.
        """
        pinned = [c for c in self.chunks if c.source == pinned_source]
        hits = [(c, s) for c, s in self.search(query, k=k + len(pinned)) if c not in pinned]
        if not hits:
            return pinned
        if self.embedder is None:
            # Dropp svake TF-IDF-treff: behold de som scorer minst 40 % av det beste.
            best = hits[0][1]
            hits = [(c, s) for c, s in hits if s >= 0.4 * best]
        else:
            hits = self._drop_weak_hybrid_hits(query, hits)
        return pinned + [c for c, _ in hits[:k]]

    def _drop_weak_hybrid_hits(self, query, hits):
        """Fjern treff som verken betyr det samme eller deler ord med spørsmålet.

        RRF tar alltid med de beste plasseringene, selv når alle treffene er
        svake. I testen dukket sertifikat-PDF-er opp på «Is he good at coding?».
        Vi beholder et treff hvis det likner nok i betydning (semantisk skår),
        eller hvis det er et sterkt ordtreff (for navn som «DNB» og «IN1020»).
        """
        semantic = self._semantic_scores(query)
        tfidf = self._tfidf_scores(query)
        # Sterke ordtreff: blant de tre beste OG minst 40 % av beste skår.
        top_tfidf = {
            i for i in tfidf.argsort()[::-1][:3] if tfidf[i] > 0 and tfidf[i] >= 0.4 * tfidf.max()
        }
        index = {id(c): i for i, c in enumerate(self.chunks)}
        kept = [
            (c, s)
            for c, s in hits
            if semantic[index[id(c)]] >= MIN_SEMANTIC_SCORE or index[id(c)] in top_tfidf
        ]
        return kept or hits[:1]  # behold alltid minst ett treff
