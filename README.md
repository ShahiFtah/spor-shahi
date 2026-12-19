# 💬 Spør Shahi

En AI-chatbot som svarer på spørsmål om meg, Shahi Ayad Ftah: utdanning, erfaring, prosjekter og ferdigheter. I stedet for å lese hele CV-en kan en arbeidsgiver bare spørre: *«Hva gjorde han i DNB?»* eller *«Har han erfaring med Python?»*

**[Prøv den her →](https://LENKE-TIL-APPEN.streamlit.app)**

![Tester](https://github.com/ShahiFtah/spor-shahi/actions/workflows/tests.yml/badge.svg)

## Hvordan den fungerer

Boten svarer som et forberedende intervju: generelle spørsmål får et helhetlig bilde, spesifikke spørsmål får et fokusert svar, og det boten ikke vet, sier den ærlig. Språkmodellen får ikke svare fra egen hukommelse, bare fra kunnskapsbasen min.

```
                 ┌─► TF-IDF (like ord) ──────────┐
Spørsmål ───────┤                                ├─► RRF ─► relevante deler + PDF-utdrag
                 └─► Embeddings (lik betydning) ─┘                    │
                                                                      ▼
            regler + språk + HELE kunnskapsbasen + relevante deler markert
                                                                      │
                                                                      ▼
                                  Språkmodell (OpenRouter) ─► svar
                                                                      │
                                                                      ▼
                             Faktasjekk: finnes alle tall i faktaene?
                               ja ─► vis svar
                               nei ─► be modellen skrive om
```

1. **Kunnskapsbase:** markdown-filer om meg i `kunnskap/`, og CV og sertifikater som PDF i `dokumenter/` (`bot/documents.py`). Telefonnumre fjernes fra PDF-teksten.
2. **Hybrid søk** (`bot/retriever.py`, `bot/embeddings.py`): TF-IDF finner like ord (gode på navn som «DNB»), og embeddings finner lik betydning (så «koding» finner «programmering», og engelske spørsmål treffer norsk tekst). Rangeringene slås sammen med **Reciprocal Rank Fusion**, og svake treff fjernes.
3. **Hele kunnskapsbasen i hver forespørsel** (`bot/prompt.py`): Kunnskapsbasen er bare rundt 5 000 tokens, så den sendes hel. Da går ikke modellen glipp av noe selv om søket bommer. Søket markerer hvilke deler som er mest relevante og henter PDF-utdrag. Kildene logges i terminalen for feilsøking, men vises ikke i chatten.
4. **Regler for intervju** (`bot/prompt.py`): Generelle spørsmål får alt i en fast prioritert rekkefølge, mens spesifikke spørsmål får bare det som spørres om. Ukjent informasjon, som lønn, oppstart og svakheter, henvises til meg. Det er egne regler mot overdrivelse, og for å skille mellom fullført og pågående, og mellom teamarbeid og eget arbeid. Koden bestemmer selv om spørsmålet er på norsk eller engelsk.
5. **Faktasjekk** (`bot/factcheck.py`): Alle tall i svaret må finnes i faktaene, som siffer eller ord («seks» = 6). Ellers skrives svaret om.
6. **LLM** (`bot/llm.py`) og **grensesnitt** (`app.py`): Gemma 4 via OpenRouters OpenAI-kompatible API, med temperatur 0 og uten «tenking», i en Streamlit-chat.

## Valg jeg har tatt

| Valg | Hvorfor |
|---|---|
| Hele kunnskapsbasen i hver forespørsel | I testene bommet søket av og til, og da manglet svaret informasjon. Med en så liten kunnskapsbase er det tryggest å sende alt. Vokser den, kan den begrenses til søketreffene uten å endre resten av koden. |
| Hybrid søk i tillegg | Søket peker ut de relevante delene, så modellen fokuserer riktig, og henter utdrag fra PDF-ene. Hvilke kilder som ble brukt, logges i terminalen. |
| RRF for å slå sammen søkene | RRF bruker bare plasseringene, så jeg slipper å vekte TF-IDF-skår mot cosinuslikhet, som er på ulike skalaer. |
| Faktasjekk av tall | I testene diktet modellen opp «2,5 år i DNB». Tall er lette å sjekke maskinelt, og oppdiktede tall er den farligste typen feil i en CV-sammenheng. |
| fastembed i stedet for sentence-transformers | Bruker ONNX i stedet for PyTorch, så installasjonen er mye mindre og passer på Streamlit Community Cloud. Faller tilbake på bare TF-IDF hvis modellen ikke kan lastes. |
| Gratis modell (Gemma 4 31B), temperatur 0, uten tenking | Appen er offentlig og må være gratis å drifte. Med tenking slått på ble svarene trege, tomme eller kuttet i testene. |
| Grense på 20 spørsmål og 500 tegn per besøk | Beskytter den gratis API-kvoten mot misbruk. |

**Kjente begrensninger:** Faktasjekken fanger oppdiktede tall, ikke alle typer feil. En overdrevet formulering uten tall må stoppes av reglene i prompten. Gratismodellen gjør av og til små språkfeil på norsk. Se [TESTRAPPORT.md](TESTRAPPORT.md) for testene og rettingene.

## Kjør lokalt

```bash
git clone https://github.com/ShahiFtah/spor-shahi.git
cd spor-shahi
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # legg inn OpenRouter-nøkkelen din
streamlit run app.py
```

Kjør testene med `pytest`.

## Teknologi

Python · Streamlit · scikit-learn · OpenAI SDK · OpenRouter · pytest · GitHub Actions
