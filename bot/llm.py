"""Snakker med språkmodellen (G-en i RAG: generation).

Boten kan bruke flere leverandører og prøver dem i rekkefølge:

1. Google Gemini (hvis GEMINI_API_KEY er satt): rask, gratisnivå, svært god på norsk.
   Flere Gemini-modeller prøves i rekkefølge, fordi Google faser ut modeller jevnlig.
2. OpenRouter (hvis OPENROUTER_API_KEY er satt): gratis åpne modeller som reserve.

Begge har et OpenAI-kompatibelt API, så vi bruker den offisielle `openai`-pakken
og bytter bare base_url. Er én leverandør opptatt, nede eller har nådd
dagsgrensen, går boten videre til neste. Besøkende merker ingenting.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from openai import OpenAI

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Modeller via Googles API, prøvd i rekkefølge. Grensene er hentet fra
# AI Studio (gratisnivå, desember 2026):
#   gemini-3.1-flash-lite   15 per minutt, 500 per døgn
#   gemini-3.5-flash-lite   15 per minutt, 500 per døgn
#   gemma-4-31b-it          30 per minutt, 14 400 per døgn, men bare 16 000 tokens
#                           per minutt (rundt to spørsmål i minuttet)
# Verdien er innstillingen for "tenking": "minimal" er nesten av for Gemini 3.
# Gemma har ingen slik innstilling (None). Google bytter ut modeller jevnlig;
# en modell som ikke finnes lenger, gir feilkode 404 og hoppes bare over.
GEMINI_MODELS = {
    "gemini-3.1-flash-lite": "minimal",
    "gemini-3.5-flash-lite": "minimal",
    "gemma-4-31b-it": None,
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DEFAULT_MODEL = "google/gemma-4-31b-it:free"
# Reserver innad i OpenRouter. Populære gratismodeller blir ofte struped av
# leverandøren i travle perioder (feilkode 429), så vi prøver en annen
# Gemma-modell og til slutt gratis-ruteren, som velger blant alle gratismodeller.
OPENROUTER_FALLBACK_MODELS = ["google/gemma-4-26b-a4b-it:free", "openrouter/free"]


@dataclass
class Provider:
    """Én leverandør: navn, klient, modell og leverandørspesifikke innstillinger."""

    name: str
    model: str
    client: object
    extra_body: dict = field(default_factory=dict)

    def create(self, messages: list[dict[str, str]], stream: bool):
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,  # 0 = mest forutsigbart og faktatro
            max_tokens=2000,
            stream=stream,
            extra_body=self.extra_body,
        )


def _client(api_key: str, base_url: str) -> OpenAI:
    # Gi opp etter 25 sekunder uten svar, og prøv ikke på nytt selv: da går vi
    # heller rett videre til neste modell, så besøkende ikke venter i minutter.
    return OpenAI(api_key=api_key, base_url=base_url, timeout=25, max_retries=0)


def providers_from_env() -> list[Provider]:
    """Bygg leverandørlisten ut fra hvilke nøkler som finnes."""
    providers: list[Provider] = []
    if key := os.getenv("GEMINI_API_KEY"):
        client = _client(key, GEMINI_BASE_URL)
        models = dict(GEMINI_MODELS)
        if chosen := os.getenv("GEMINI_MODEL"):  # egen modell først, hvis valgt
            models = {chosen: models.get(chosen, "minimal"), **models}
        for model, effort in models.items():
            providers.append(
                Provider(
                    name="gemini",
                    model=model,
                    client=client,
                    extra_body={"reasoning_effort": effort} if effort else {},
                )
            )
    if key := os.getenv("OPENROUTER_API_KEY"):
        model = os.getenv("MODEL", OPENROUTER_DEFAULT_MODEL)
        providers.append(
            Provider(
                name="openrouter",
                model=model,
                client=_client(key, os.getenv("BASE_URL", OPENROUTER_BASE_URL)),
                extra_body={
                    # Tenkende modeller brukte opptil ett minutt i testene, og noen
                    # ganger hele token-budsjettet, så svaret ble tomt eller kuttet.
                    "reasoning": {"enabled": False},
                    # OpenRouter prøver modellene i rekkefølge hvis den første feiler.
                    "models": [model, *OPENROUTER_FALLBACK_MODELS],
                },
            )
        )
    if not providers:
        raise RuntimeError(
            "Mangler API-nøkkel. Legg GEMINI_API_KEY og/eller OPENROUTER_API_KEY "
            "i .env eller i Streamlit secrets."
        )
    return providers


class LLM:
    def __init__(self, providers: list[Provider] | None = None, log: Callable = print):
        self.providers = providers if providers is not None else providers_from_env()
        self.log = log
        self.last_model: str | None = None  # hvilken modell som svarte sist

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Strøm svaret bit for bit fra første leverandør som svarer."""
        last_error: Exception | None = None
        for provider in self.providers:
            started = False
            try:
                model_used, finish_reason = None, None
                for event in provider.create(messages, stream=True):
                    model_used = getattr(event, "model", None) or model_used
                    if not event.choices:
                        continue
                    choice = event.choices[0]
                    finish_reason = choice.finish_reason or finish_reason
                    if choice.delta and choice.delta.content:
                        started = True
                        yield choice.delta.content
                # "stop" = ferdig, "length" = svaret ble kuttet fordi det ble for langt.
                self.last_model = f"{provider.name} · {model_used or provider.model}"
                self.log(f"LLM: {provider.name} modell={model_used} stopp={finish_reason}")
                if finish_reason == "length":
                    yield " …"
                return
            except Exception as err:
                if started:  # feil midt i et svar: ikke bland to svar sammen
                    raise
                self.log(f"LLM: {provider.name}/{provider.model} feilet, prøver neste: {err!r}")
                last_error = err
        raise last_error  # alle leverandørene feilet

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Hent hele svaret på én gang (brukes når et svar skrives om)."""
        last_error: Exception | None = None
        for provider in self.providers:
            try:
                response = provider.create(messages, stream=False)
                choice = response.choices[0]
                self.last_model = f"{provider.name} · {response.model or provider.model}"
                self.log(
                    f"LLM (omskriving): {provider.name} modell={response.model} "
                    f"stopp={choice.finish_reason}"
                )
                return choice.message.content or ""
            except Exception as err:
                self.log(f"LLM: {provider.name}/{provider.model} feilet, prøver neste: {err!r}")
                last_error = err
        raise last_error
