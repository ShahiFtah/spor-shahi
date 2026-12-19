"""Semantisk søk: gjør tekst om til vektorer som fanger betydningen.

TF-IDF matcher bare like bokstaver, så «koding» finner ikke «programmering»,
og et engelsk spørsmål finner ikke alltid norsk tekst. En embedding-modell
gjør hver tekst om til en vektor der tekster med lik BETYDNING havner nær
hverandre, uansett ord og språk.

Vi bruker fastembed (ONNX, uten PyTorch), så pakken er liten nok for
Streamlit Community Cloud. Modellen lastes ned automatisk første gang
(ca. 220 MB) og kjører lokalt, så det koster ingenting.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# Flerspråklig modell som støtter norsk og engelsk.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

Embedder = Callable[[list[str]], np.ndarray]


def load_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Embedder | None:
    """Last embedding-modellen. Returnerer None hvis det ikke går.

    Da faller appen tilbake på vanlig TF-IDF-søk i stedet for å krasje,
    for eksempel hvis maskinen er uten nett første gang.
    """
    try:
        from fastembed import TextEmbedding

        model = TextEmbedding(model_name)
    except Exception as err:  # mangler pakke, nett eller diskplass
        print(f"Semantisk søk er av (bruker bare TF-IDF): {err!r}")
        return None

    def embed(texts: list[str]) -> np.ndarray:
        vectors = np.array(list(model.embed(texts)), dtype=np.float32)
        # Normaliser, så prikkproduktet blir cosinuslikhet.
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    return embed
