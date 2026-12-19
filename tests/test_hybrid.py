from pathlib import Path

import numpy as np

from bot.documents import clean_text, load_pdf_chunks, split_text
from bot.retriever import Chunk, Retriever

ROOT = Path(__file__).parent.parent


def fake_embedder(texts):
    """Liten erstatning for embedding-modellen i testene.

    Gir vektorer ut fra noen få "betydninger", så vi kan teste at det
    semantiske søket finner tekst uten felles ord (koding -> programmering).
    """
    topics = [("kod", "cod", "program", "develop"), ("butikk", "kiwi", "kunde", "shop")]
    vectors = []
    for t in texts:
        t = t.lower()
        v = [float(any(w in t for w in words)) for words in topics] + [0.1]
        vectors.append(v)
    a = np.array(vectors, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


CHUNKS = [
    Chunk("a.md", "Programmering", "Python, Java og Kotlin."),
    Chunk("a.md", "Butikkmedarbeider i Kiwi", "Kundeservice i butikk."),
    Chunk("a.md", "Idrett", "Svømt 10 km."),
]


def test_uten_embedder_er_det_bare_tfidf():
    assert Retriever(CHUNKS).mode == "TF-IDF"


def test_hybrid_finner_betydning_uten_felles_ord():
    # "coding" deler nesten ingen bokstaver med "Programmering", men
    # embedderen vet at de betyr det samme.
    r = Retriever(CHUNKS, embedder=fake_embedder)
    assert r.mode.startswith("hybrid")
    top = r.search("Is he good at coding?", k=1)[0][0]
    assert top.title == "Programmering"


def test_hybrid_beholder_ordtreff():
    r = Retriever(CHUNKS, embedder=fake_embedder)
    assert r.search("svømt 10 km", k=1)[0][0].title == "Idrett"


def test_telefonnummer_fjernes():
    text = "Oslo · +47 973 55 238 · e-post"
    assert "973" not in clean_text(text)
    assert "97355238" not in clean_text("Ring 97355238")


def test_split_text_lager_korte_biter():
    parts = split_text("linje\n" * 500, max_chars=100)
    assert all(len(p) <= 110 for p in parts)


def test_pdf_ene_leses_og_inneholder_ikke_telefonnummer():
    chunks = load_pdf_chunks(ROOT / "dokumenter")
    assert chunks, "fant ingen PDF-er i dokumenter/"
    all_text = " ".join(c.text for c in chunks)
    assert "Sunify" in all_text  # fra den engelske CV-en
    assert "973" not in all_text


def test_svake_treff_fjernes_i_hybrid():
    chunks = CHUNKS + [Chunk("sertifikat.pdf", "side 1, del 1", "Certificate of Completion")]
    r = Retriever(chunks, embedder=fake_embedder)
    titles = [c.title for c in r.context_for("Is he good at coding?", k=5, pinned_source=None)]
    assert titles[0] == "Programmering"
    assert "side 1, del 1" not in titles  # urelatert sertifikat skal ikke med
