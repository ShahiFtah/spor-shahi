"""Automatisk faktasjekk av tall i svaret.

I testene diktet modellen opp «2,5 år i DNB» (riktig: 5 måneder). Tall er
lette å sjekke maskinelt: hvert tall i svaret må finnes i faktaene, enten
som siffer eller som ord («seks» = 6). Finner vi et tall som ikke står
der, ber vi modellen skrive svaret på nytt.

Sjekken fanger ikke alle feil, bare oppdiktede tall, datoer og antall.
Resten styres av reglene i systemprompten.
"""

from __future__ import annotations

import re

NUMBER_WORDS = {
    "null": 0, "en": 1, "ett": 1, "én": 1, "to": 2, "tre": 3, "fire": 4,
    "fem": 5, "seks": 6, "sju": 7, "syv": 7, "åtte": 8, "ni": 9, "ti": 10,
    "elleve": 11, "tolv": 12, "tjue": 20,
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "twenty": 20,
}
ALWAYS_ALLOWED = {"0", "1", "2"}  # for vanlige til å gi falske alarmer

NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")


def _normalize(number: str) -> str:
    return number.replace(",", ".").lstrip("0") or "0"


def numbers_in(text: str) -> set[str]:
    found = {_normalize(n) for n in NUMBER_PATTERN.findall(text)}
    for word in re.findall(r"[a-zæøåé]+", text.lower()):
        if word in NUMBER_WORDS:
            found.add(str(NUMBER_WORDS[word]))
    return found


def unsupported_numbers(answer: str, facts: str) -> list[str]:
    """Tall i svaret som ikke finnes i faktaene."""
    allowed = numbers_in(facts) | ALWAYS_ALLOWED
    in_answer = {_normalize(n) for n in NUMBER_PATTERN.findall(answer)}
    return sorted(n for n in in_answer if n not in allowed)


def correction_message(bad_numbers: list[str]) -> str:
    return (
        "Svaret ditt inneholder tall som ikke står i FAKTA: "
        + ", ".join(bad_numbers)
        + ". Skriv hele svaret på nytt. Bruk bare tall, datoer og varigheter "
        "som står i FAKTA, og ikke nevn denne rettingen."
    )


# Ord som avslører hvordan boten er bygd, og som ikke skal stå i et svar.
FORBIDDEN_PATTERNS = [
    r"\bFAKTA\b", r"\bkonteksten\b", r"\bkunnskapsbasen\b", r"provided (facts|information|context)",
    r"\bthe facts\b", r"\bthe context\b", r"^\s*svar:",
]


def forbidden_phrases(answer: str) -> list[str]:
    found = []
    for pattern in FORBIDDEN_PATTERNS:
        match = re.search(pattern, answer, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            found.append(match.group(0).strip())
    return found


def problems_in(answer: str, facts: str) -> str | None:
    """Beskjed til modellen om hva som må rettes, eller None hvis svaret er ok."""
    bad_numbers = unsupported_numbers(answer, facts)
    phrases = forbidden_phrases(answer)
    if not bad_numbers and not phrases:
        return None
    parts = []
    if bad_numbers:
        parts.append(
            "Svaret inneholder tall som ikke står i FAKTA: " + ", ".join(bad_numbers)
            + ". Bruk bare tall, datoer og varigheter som står i FAKTA."
        )
    if phrases:
        parts.append(
            "Svaret nevner ord som avslører hvordan du er bygd ("
            + ", ".join(phrases) + "). Ikke bruk dem."
        )
    return " ".join(parts) + " Skriv hele svaret på nytt, og ikke nevn denne rettingen."


EMAIL = "shahi55@outlook.com"
# E-postadressen når den står synlig, og ikke allerede er del av en lenke.
BARE_EMAIL = re.compile(r"(?<![\w.:\[(])" + re.escape(EMAIL) + r"(?![\w\])])")
MAILTO_BRACKETED = re.compile(r"\[" + re.escape(EMAIL) + r"\]\(mailto:" + re.escape(EMAIL) + r"\)")


def link_email(answer: str, english: bool = False) -> str:
    """Vis e-posten som en lenke i stedet for som synlig adresse.

    Modellen følger vanligvis regelen om å lenke, men dette er et
    sikkerhetsnett: en synlig adresse blir gjort om til en mailto-lenke.
    """
    text = "send Shahi an email" if english else "send Shahi en e-post"
    link = f"[{text}](mailto:{EMAIL})"
    answer = MAILTO_BRACKETED.sub(link, answer)
    return BARE_EMAIL.sub(link, answer)
