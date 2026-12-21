"""Spør Shahi – en AI-assistent som svarer på spørsmål om Shahi Ayad Ftah.

Kjør lokalt:  streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import time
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
    "Hvilke prosjekter har han bygget?",
]
EXAMPLES_EN = [
    "Who is Shahi?",
    "Why should we hire him?",
    "What did he do at DNB?",
    "What projects has he built?",
]

# Skriv logger med en gang. Ellers holder Python dem tilbake på serveren,
# og feilmeldinger vises ikke i loggen på Streamlit Cloud.
sys.stdout.reconfigure(line_buffering=True)

load_dotenv()
# På Streamlit Community Cloud ligger nøkkelen i st.secrets i stedet for .env
try:
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "OPENROUTER_API_KEY", "MODEL", "BASE_URL"):
        # Les alltid på nytt fra Secrets, så nye eller endrede nøkler
        # virker med en gang uten at appen må startes på nytt.
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except FileNotFoundError:
    pass


@st.cache_resource(show_spinner="Laster inn kunnskapsbasen ...")
def get_retriever() -> Retriever:
    # Bygges én gang og gjenbrukes for alle brukere. Første gang lastes
    # embedding-modellen ned (ca. 220 MB), så oppstarten tar litt tid.
    return Retriever.from_folder(KNOWLEDGE_DIR, PDF_DIR, embedder=load_embedder())


def get_llm() -> LLM:
    # Lages på nytt for hvert spørsmål (det er billig). Tidligere ble den lagret
    # i hukommelsen, og da ble en ny API-nøkkel ikke tatt i bruk før appen
    # ble startet på nytt.
    return LLM()


def knowledge_chunks() -> list:
    """Alle tekstbitene fra markdown-filene, altså hele kunnskapsbasen."""
    return [c for c in get_retriever().chunks if c.source.endswith(".md")]


def is_daily_limit(err: Exception) -> bool:
    """Skiller dagsgrensen for kontoen fra midlertidig travelhet hos modellen."""
    text = str(err).lower()
    return any(marker in text for marker in ("per-day", "per day", "perday"))


def friendly_error(err: Exception, english: bool = False) -> str:
    """Forklar feilen for besøkende uten tekniske detaljer."""
    name = type(err).__name__
    contact = "[send Shahi an email](mailto:shahi55@outlook.com)" if english else "[send Shahi en e-post](mailto:shahi55@outlook.com)"
    if name == "RateLimitError" and not is_daily_limit(err):
        return (
            "The AI model is very busy right now. Please try again in a minute."
            if english
            else "AI-modellen er veldig opptatt akkurat nå. Prøv igjen om et minutt."
        )
    if name == "RateLimitError":
        return (
            f"The assistant has reached today's limit of free questions. Please try again tomorrow, or {contact}."
            if english
            else f"Assistenten har nådd dagens grense for gratis spørsmål. Prøv igjen i morgen, eller {contact}."
        )
    if name in ("AuthenticationError", "PermissionDeniedError") or "API-nøkkel" in str(err):
        return (
            f"The assistant is temporarily unavailable. In the meantime, you can {contact}."
            if english
            else f"Assistenten er midlertidig utilgjengelig. I mellomtiden kan du {contact}."
        )
    return (
        "Sorry, something went wrong. Please try again in a moment."
        if english
        else "Beklager, noe gikk galt. Prøv igjen om litt."
    )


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
    llm = None
    try:
        llm = get_llm()
        with st.spinner("Tenker ..."):
            answer = ""
            try:
                for token in llm.stream(messages):
                    answer += token
                    placeholder.markdown(answer + " ▌")
            except Exception as err:
                # Er modellen bare midlertidig opptatt (ikke dagsgrensen),
                # venter vi litt og prøver én gang til.
                if type(err).__name__ != "RateLimitError" or is_daily_limit(err):
                    raise
                print(f"Modellen er opptatt, prøver igjen: {err!r}")
                time.sleep(4)
                answer = llm.complete(messages)
            # Gratismodeller gir av og til et tomt svar. Da prøver vi én gang til.
            if not answer.strip():
                answer = llm.complete(messages)

        # Faktasjekk: oppdiktede tall, eller ord som "FAKTA" og "konteksten"?
        problem = problems_in(answer, facts)
        if problem:
            print(f"Faktasjekk: {problem} Skriver om.")
            placeholder.info("Dobbeltsjekker fakta i svaret ...")
            retry = messages + [
                {"role": "assistant", "content": answer},
                {"role": "user", "content": problem},
            ]
            answer = llm.complete(retry) or answer

        if not answer.strip():
            answer = "Jeg fikk ikke noe svar fra språkmodellen. Prøv å spørre igjen."
            placeholder.warning(answer)
        else:
            answer = link_email(answer, english=detect_language(question) == "engelsk")
            placeholder.markdown(answer)
    except Exception as err:  # vis en vennlig feilmelding i stedet for krasj
        answer = friendly_error(err, english=detect_language(question) == "engelsk")
        placeholder.error(answer)
        print(f"LLM-feil: {err!r}")
    if llm is not None and llm.last_model:
        st.session_state.last_model = llm.last_model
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
            "språkmodell via **Google Gemini** og **OpenRouter**. Teknikken heter *RAG* "
            "(retrieval-augmented generation), med hybrid søk og automatisk faktasjekk.\n\n"
            "[Kildekode på GitHub](https://github.com/ShahiFtah) · "
            "[LinkedIn](https://www.linkedin.com/in/shahiftah/) · "
            "[Portefølje](https://shahiftah.me/)"
        )
        st.caption(f"Søkemetode: {get_retriever().mode}")
        if st.session_state.get("last_model"):
            st.caption(f"Siste svar fra: {st.session_state.last_model}")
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
