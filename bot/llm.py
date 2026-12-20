"""Snakker med språkmodellen (G-en i RAG: generation).

Vi bruker OpenRouter, som har et OpenAI-kompatibelt API. Da kan vi bruke
den offisielle `openai`-pakken og bare bytte base_url. Fordelen er at du
kan bytte modell (Llama, Claude, GPT, Gemini ...) ved å endre én
miljøvariabel, uten å røre koden.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

from openai import OpenAI

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
# Hovedmodell: Googles Gemma 4 31B. Rask, god på norsk og stabil.
DEFAULT_MODEL = "google/gemma-4-31b-it:free"
# Reserver hvis hovedmodellen er opptatt. Populære gratismodeller blir ofte
# struped av leverandøren i travle perioder (feilkode 429), så vi prøver en
# annen Gemma-modell og til slutt OpenRouters gratis-ruter, som velger blant
# alle gratismodeller. Alle er gratis, så en reserve kan aldri koste penger.
FALLBACK_MODELS = ["google/gemma-4-26b-a4b-it:free", "openrouter/free"]


class LLM:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ):
        api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Mangler OPENROUTER_API_KEY. Legg den i .env eller i Streamlit secrets."
            )
        self.model = model or os.getenv("MODEL", DEFAULT_MODEL)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or os.getenv("BASE_URL", DEFAULT_BASE_URL),
            timeout=60,  # gi opp etter ett minutt i stedet for å henge for alltid
            max_retries=1,
        )

    def _create(self, messages: list[dict[str, str]], stream: bool):
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,  # 0 = mest forutsigbart og faktatro
            max_tokens=2000,
            stream=stream,
            # Slå av "tenking" (reasoning). Testene viste at tenkende modeller
            # brukte opptil ett minutt, og noen ganger hele token-budsjettet, så
            # svaret ble tomt eller kuttet midt i en setning.
            extra_body={
                "reasoning": {"enabled": False},
                # OpenRouter prøver modellene i rekkefølge hvis den første feiler.
                "models": [self.model, *FALLBACK_MODELS],
            },
        )

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Strøm svaret bit for bit, så brukeren ser teksten mens den skrives."""
        model_used, finish_reason = None, None
        for event in self._create(messages, stream=True):
            model_used = getattr(event, "model", None) or model_used
            if not event.choices:
                continue
            choice = event.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            if choice.delta and choice.delta.content:
                yield choice.delta.content
        # Logg i terminalen hvilken modell som svarte og hvorfor den stoppet.
        # "stop" = ferdig, "length" = svaret ble kuttet fordi det ble for langt.
        print(f"LLM: modell={model_used} stopp={finish_reason}")
        if finish_reason == "length":
            yield " …"

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Hent hele svaret på én gang (brukes når et svar skrives om)."""
        response = self._create(messages, stream=False)
        choice = response.choices[0]
        print(f"LLM (omskriving): modell={response.model} stopp={choice.finish_reason}")
        return choice.message.content or ""
