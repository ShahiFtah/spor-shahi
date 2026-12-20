# Prosjekter

Alle prosjektene ligger på GitHub: https://github.com/ShahiFtah

Oversikt over de viktigste programmeringsprosjektene: Sunify (Android-app for solceller, Kotlin), Fingerdeteksjon (styre PC-en med håndbevegelser, Python), Bursdagstracker (fullstack-app, React og Supabase), AI-chatbot (Python og Flask), Spør Shahi (denne RAG-chatboten, Python), UDP Directory Service (C), hendelsesdrevne mikrotjenester (TypeScript), labyrintløser og legesystem (Java).

## Spør Shahi (denne chatboten)
Python, Streamlit, scikit-learn, fastembed, pypdf, Google Gemini og OpenRouter.
En chatbot som svarer på spørsmål om Shahi ut fra en egen kunnskapsbase av tekstfiler og PDF-er (CV og sertifikater). Den bruker hybrid søk (TF-IDF for like ord og embeddings for lik betydning, slått sammen med Reciprocal Rank Fusion) for å finne de mest relevante delene. Svarene faktasjekkes automatisk: står det et tall i svaret som ikke finnes i kunnskapsbasen, skrives svaret om. Er én AI-leverandør opptatt, går boten automatisk videre til neste. Prosjektet har automatiske tester og en testrapport som viser hvordan boten er forbedret.

## Sunify – solcelle-app (bachelorprosjekt)
Kotlin, Jetpack Compose, Ktor, MVVM, MET-API, Google Maps.
En Android-app som anslår om solcellepanel på taket lønner seg. Brukeren oppgir adressen sin, og appen bruker værdata fra Meteorologisk institutt til å anslå produksjon, besparelse og nedbetalingstid. Laget i et team på seks personer med smidige metoder, som en del av bacheloren (20 studiepoeng).
Kode: https://github.com/ShahiFtah/Sunify_SolcelleApp

## Fingerdeteksjon
Python, MediaPipe, OpenCV, NumPy.
Tre små apper som styrer datamaskinen med håndbevegelser via webkamera. Å klype tommel og pekefinger sammen gir et klikk, og en åpen hånd scroller.
Kode: https://github.com/ShahiFtah/finger-detection-projects

## Bursdagstracker
React, Vite, Supabase, Resend, Vercel.
En fullstack-app for å holde oversikt over bursdager i en organisasjon. Brukere logger inn med Google, og en planlagt jobb sender bursdagshilsener på e-post hver morgen. Laget med tanke på universell utforming (tastatur og skjermleser).
Kode: https://github.com/ShahiFtah/Bursdagstracker-auth

## AI-chatbot
Python, Flask, HTML/CSS, OpenRouter.
Et chat-grensesnitt på nett drevet av en gratis Llama 3.3-modell via OpenRouter. API-nøkkelen holdes utenfor koden på GitHub.
Kode: https://github.com/ShahiFtah/LLM---CHATBOT

## UDP Directory Service
C, nettverksprogrammering.
En katalogtjeneste (mappetre) over UDP, med kvitteringer (acknowledgments) for pålitelig levering.
Kode: https://github.com/ShahiFtah/UDP-Directory-Service-Client

## Hendelsesdrevne mikrotjenester
TypeScript.
Workshop-prosjekt fra Telenors Blå sone-program om hendelsesdrevet mikrotjenestearkitektur.
Kode: https://github.com/ShahiFtah/Blue-Zone-participant---Event-Driven-Microservices-Workshop

## Labyrintløser
Java, rekursjon.
Finner alle utganger fra et startpunkt, også i labyrinter med sykler.
Kode: https://github.com/ShahiFtah/Labyrint

## Legesystem
Java, objektorientert programmering.
System for å håndtere legemidler, resepter og leger, inkludert spesialister med rett til å skrive ut narkotiske legemidler.
Kode: https://github.com/ShahiFtah/Legesystem

## Andre prosjekter
- Game of Life i Python, Java og med GUI.
- Abstrakte datastrukturer i Java: stakker, køer, prioritetskøer (min/max-heap), lenkede lister og arraylister.
- AquaFlow (grafer over vanndata), MyOwnFlappyBird, Note-app, Sorting-Algorithm og Emoji Frenzy.
