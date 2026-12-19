from pathlib import Path

import pytest

from bot.prompt import build_messages
from bot.retriever import Retriever, split_markdown

KNOWLEDGE_DIR = Path(__file__).parent.parent / "kunnskap"


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    return Retriever.from_folder(KNOWLEDGE_DIR)


def test_split_markdown_lager_en_chunk_per_seksjon():
    text = "# Tittel\nIntro\n## A\ntekst a\n## B\ntekst b\n"
    chunks = split_markdown(text, "test.md")
    assert [c.title for c in chunks] == ["Tittel", "A", "B"]
    assert chunks[1].text == "tekst a"


def test_tomme_seksjoner_hoppes_over():
    chunks = split_markdown("# T\n## Tom\n\n## Full\nx\n", "t.md")
    assert [c.title for c in chunks] == ["Full"]


@pytest.mark.parametrize(
    "question, expected_in_top",
    [
        ("Hva gjorde han i DNB?", "DNB"),
        ("What did he do at DNB?", "DNB"),
        ("Fortell om solcelle-appen", "Sunify"),
        ("Har han vært gruppelærer?", "Gruppelærer"),
        ("Hvilke sertifikater har han fra Forage?", "Jobbsimuleringer"),
        ("Hvordan kan jeg kontakte ham?", "Kontakt"),
        ("hvorfor er shahi god i koding", "Programmering og koding"),
        ("er han flink til å kode?", "Programmering og koding"),
        ("Is he a good developer?", "Programmering og koding"),
        # Fra testkjøringen 19.12: disse traff feil seksjon før rettingen.
        ("Hva har Shahi jobbet med?", "Oversikt: hvor Shahi har jobbet"),
        ("Hvilke sertifiseringer har han?", "Oversikt over alle sertifiseringer"),
    ],
)
def test_finner_riktig_seksjon(retriever, question, expected_in_top):
    top = retriever.search(question, k=3)
    titles = " ".join(chunk.title for chunk, _ in top)
    assert expected_in_top in titles


def test_profilen_er_alltid_med_i_konteksten(retriever):
    chunks = retriever.context_for("What languages does he speak?", k=3)
    titles = [c.title for c in chunks]
    assert "Språk" in titles  # kommer fra profilen, ikke søket
    assert 1 <= len([c for c in chunks if c.source != "01_profil.md"]) <= 3
    assert len(set(chunks)) == len(chunks)  # ingen duplikater


def test_tomt_sporsmal_gir_ingen_treff(retriever):
    assert retriever.search("   ") == []


def test_build_messages_sender_hele_kunnskapsbasen(retriever):
    knowledge = [c for c in retriever.chunks if c.source.endswith(".md")]
    relevant = retriever.context_for("DNB", k=2)
    history = [{"role": "user", "content": f"m{i}"} for i in range(10)]
    messages = build_messages("Hei?", knowledge, relevant, history, max_history=4)
    system = messages[0]["content"]
    assert messages[0]["role"] == "system"
    # Hele kunnskapsbasen er med, ikke bare søketreffene:
    for word in ("DNB", "Kiwi", "Sunify", "Røyksuger", "Elements of AI", "mailto:shahi55@outlook.com"):
        assert word in system
    assert "MEST RELEVANT FOR DETTE SPØRSMÅLET" in system
    assert len(messages) == 1 + 4 + 1
    assert messages[-1] == {"role": "user", "content": "Hei?"}


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Why would he be a good fit for a product role?", "engelsk"),
        ("What did he do at DNB?", "engelsk"),
        ("Hva gjorde han i DNB?", "norsk"),
        ("Hvorfor er Shahi god i koding?", "norsk"),
        ("Fortell om Sunify-prosjektet", "norsk"),
    ],
)
def test_detect_language(question, expected):
    from bot.prompt import detect_language

    assert detect_language(question) == expected


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Hvem er Shahi?", "generelt"),
        ("Hvorfor bør vi ansette ham?", "generelt"),
        ("Why should we hire him?", "generelt"),
        ("What are his strengths?", "generelt"),
        ("Fortell om en gang han jobbet i team og måtte håndtere en konflikt", "eksempel"),
        ("Tell me about a time he worked under pressure", "eksempel"),
        ("Hva gjorde han i DNB?", "spesifikt"),
        ("Fortell om Sunify-prosjektet", "spesifikt"),
        ("What projects has he built?", "spesifikt"),
    ],
)
def test_classify_question(question, expected):
    from bot.prompt import classify_question

    assert classify_question(question) == expected
