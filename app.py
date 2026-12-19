"""Spør Shahi – en AI-assistent som svarer på spørsmål om Shahi Ayad Ftah.

Kjør lokalt:  streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from bot.embeddings import load_embedder
from bot.factcheck import link_email, problems_in
from bot.llm import LLM
from bot.prompt import build_facts, build_messages, detect_language
from bot.retriever import Retriever

KNOWLEDGE_DIR = Path(__file__).parent / "kunnskap"
PDF_DIR = Path(__file__).parent / "dokumenter"
TOP_K = 6                 # antall relevante tekstbiter søket peker ut
MAX_QUESTION_CHARS = 500  # hindrer misbruk med svært lange meldinger
MAX_QUESTIONS = 20        # per besøk, så den gratis API-kvoten ikke brukes opp

EXAMPLES = [
    "Hvem er Shahi?",
    "Hvorfor bør vi ansette ham?",
    "Hva gjorde han i DNB?",
    "What projects has he built?",
]
EXAMPLES_EN = [
    "Who is Shahi?",
    "Why should we hire him?",
    "What did he do at DNB?",
    "What projects has he built?",
]

load_dotenv()
# På Streamlit Community Cloud ligger nøkkelen i st.secrets i stedet for .env
try:
    for key in ("OPENROUTER_API_KEY", "MODEL", "BASE_URL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = st.secrets[key]
except FileNotFoundError:
    pass


@st.cache_resource(show_spinner="Laster inn kunnskapsbasen ...")
def get_retriever() -> Retriever:
    # Bygges én gang og gjenbrukes for alle brukere. Første gang lastes
    # embedding-modellen ned (ca. 220 MB), så oppstarten tar litt tid.
    return Retriever.from_folder(KNOWLEDGE_DIR, PDF_DIR, embedder=load_embedder())


@st.cache_resource
def get_llm() -> LLM:
    return LLM()


def knowledge_chunks() -> list:
    """Alle tekstbitene fra markdown-filene, altså hele kunnskapsbasen."""
    return [c for c in get_retriever().chunks if c.source.endswith(".md")]


def answer_question(question: str, history: list[dict[str, str]]) -> tuple[str, list[str]]:
    """Finn relevante kilder, strøm svaret, faktasjekk det, og skriv om ved behov."""
    # Oppfølgingsspørsmål som "kan du si mer?" har få ord å søke på, så vi
    # søker med forrige spørsmål i tillegg.
    previous = [m["content"] for m in history if m["role"] == "user"]
    search_query = f"{previous[-1]} {question}" if previous else question
    relevant = get_retriever().context_for(search_query, k=TOP_K)
    sources = [c.label for c in relevant if c.source != "01_profil.md"]

    knowledge = knowledge_chunks()
    messages = build_messages(question, knowledge, relevant, history)
    facts = build_facts(knowledge, relevant)

    placeholder = st.empty()
    try:
        with st.spinner("Tenker ..."):
            answer = ""
            for token in get_llm().stream(messages):
                answer += token
                placeholder.markdown(answer + " ▌")
            # Gratismodeller gir av og til et tomt svar. Da prøver vi én gang til.
            if not answer.strip():
                answer = get_llm().complete(messages)

        # Faktasjekk: oppdiktede tall, eller ord som "FAKTA" og "konteksten"?
        problem = problems_in(answer, facts)
        if problem:
            print(f"Faktasjekk: {problem} Skriver om.")
            placeholder.info("Dobbeltsjekker fakta i svaret ...")
            retry = messages + [
                {"role": "assistant", "content": answer},
                {"role": "user", "content": problem},
            ]
            answer = get_llm().complete(retry) or answer

        if not answer.strip():
            answer = "Jeg fikk ikke noe svar fra språkmodellen. Prøv å spørre igjen."
            placeholder.warning(answer)
        else:
            answer = link_email(answer, english=detect_language(question) == "engelsk")
            placeholder.markdown(answer)
    except Exception as err:  # vis en vennlig feilmelding i stedet for krasj
        answer = "Beklager, noe gikk galt med språkmodellen. Prøv igjen om litt."
        placeholder.error(answer)
        print(f"LLM-feil: {err!r}")
    return answer, sources


# Widget-modus: når appen vises inni shahiftah.me (?widget=1&lang=en).
# Da står tittelen allerede i nettsidens eget panel, så appen vises kompakt.
WIDGET = st.query_params.get("widget") == "1"
ENGLISH = st.query_params.get("lang") == "en"

st.set_page_config(
    page_title="Spør Shahi",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed" if WIDGET else "auto",
)

if WIDGET:
    # Mindre luft rundt innholdet, så det passer i et lite panel.
    st.markdown(
        "<style>.block-container{padding:1rem 1rem 5rem !important}</style>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Ask anything about Shahi, like in an interview. Answers are based only on "
        "information from Shahi himself, but the AI can make mistakes."
        if ENGLISH
        else "Spør om alt du lurer på om Shahi, som i et intervju. Svarene bygger kun på "
        "informasjon fra Shahi selv, men AI kan ta feil."
    )
else:
    st.title("💬 Spør Shahi")
    st.caption(
        "Spør om alt du lurer på om Shahi Ayad Ftah, som i et intervju: utdanning, "
        "erfaring, prosjekter, ferdigheter og sertifiseringer. Svarene bygger kun på "
        "informasjon fra Shahi selv."
    )

# Sidepanelet vises bare i full versjon, ikke i widgeten på nettsiden.
if not WIDGET:
    with st.sidebar:
        st.subheader("Om prosjektet")
        st.markdown(
            "Laget med **Python**, **Streamlit**, **scikit-learn**, **fastembed** og en "
            "språkmodell via **OpenRouter**. Teknikken heter *RAG* "
            "(retrieval-augmented generation), med hybrid søk og automatisk faktasjekk.\n\n"
            "[Kildekode på GitHub](https://github.com/ShahiFtah) · "
            "[LinkedIn](https://www.linkedin.com/in/shahiftah/) · "
            "[Portefølje](https://shahiftah.me/)"
        )
        st.caption(f"Søkemetode: {get_retriever().mode}")
        if st.button("Start ny samtale"):
            st.session_state.messages = []
            st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Eksempelspørsmål som knapper når samtalen er tom
clicked = None
if not st.session_state.messages:
    examples = EXAMPLES_EN if ENGLISH else EXAMPLES
    cols = st.columns(1 if WIDGET else 2)
    for i, example in enumerate(examples):
        if cols[i % len(cols)].button(example, use_container_width=True):
            clicked = example

placeholder_text = "Ask about Shahi ..." if ENGLISH else "Spør om Shahi ..."
question = st.chat_input(placeholder_text) or clicked

if question:
    asked = sum(m["role"] == "user" for m in st.session_state.messages)
    if asked >= MAX_QUESTIONS:
        st.warning(
            "Du har nådd grensen for denne samtalen. Ta gjerne kontakt med Shahi "
            "direkte: [send en e-post](mailto:shahi55@outlook.com)."
        )
        st.stop()

    question = question[:MAX_QUESTION_CHARS]
    history = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
    ]

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer, sources = answer_question(question, history)
        # Kildene vises ikke i chatten, men logges i terminalen for feilsøking.
        print(f"Kilder: {sources}")

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
