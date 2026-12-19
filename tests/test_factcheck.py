from pathlib import Path

from bot.factcheck import numbers_in, unsupported_numbers
from bot.prompt import build_facts
from bot.retriever import Retriever

FACTS = "Bedriftsrådgiver i DNB i 5 måneder. Over 600 bedriftskunder. Team på seks."


def test_oppdiktede_tall_oppdages():
    assert unsupported_numbers("Han jobbet 2,5 år i DNB.", FACTS) == ["2.5"]
    assert unsupported_numbers("He has 10 years of experience.", FACTS) == ["10"]


def test_riktige_tall_godtas():
    assert unsupported_numbers("Han var i DNB i 5 måneder og hadde 600+ kunder.", FACTS) == []


def test_tall_skrevet_med_ord_i_faktaene_godtas():
    assert "6" in numbers_in(FACTS)  # «seks»
    assert unsupported_numbers("Sunify ble laget av et 6-personers team.", FACTS) == []


def test_ekte_svar_fra_testene_godtas_mot_ekte_fakta():
    # Svar som var riktige i testkjøringen skal ikke gi falsk alarm.
    root = Path(__file__).parent.parent
    r = Retriever.from_folder(root / "kunnskap", root / "dokumenter")
    knowledge = [c for c in r.chunks if c.source.endswith(".md")]
    facts = build_facts(knowledge, [])
    answer = (
        "Sunify var et 20 studiepoeng stort prosjekt i et team på seks personer. "
        "Han var gruppelærer i IN1020 fra august 2023 til desember 2025 for 20–30 "
        "studenter, og veiledet over 600 bedriftskunder i DNB i 2026. Han har over "
        "20 prosjekter på GitHub og deltok i IFI50-jubileet og Gründerskolen 2027."
    )
    assert unsupported_numbers(answer, facts) == []
    assert unsupported_numbers("Han har vært i DNB siden 2019.", facts) == []  # 2019 finnes
    assert unsupported_numbers("Han jobbet 2,5 år i DNB.", facts) == ["2.5"]


def test_avslorende_ord_oppdages():
    from bot.factcheck import forbidden_phrases, problems_in

    assert forbidden_phrases("Hva FAKTA sier om Shahis rolle") == ["FAKTA"]
    assert forbidden_phrases("not specified in the provided facts") == ["provided facts"]
    assert forbidden_phrases("Shahi jobbet i DNB.") == []
    assert problems_in("Shahi jobbet i DNB i 5 måneder.", FACTS) is None
    assert "FAKTA" in problems_in("Ifølge FAKTA jobbet han 2,5 år.", FACTS)


def test_epost_blir_lenke():
    from bot.factcheck import link_email

    link = "[send Shahi en e-post](mailto:shahi55@outlook.com)"
    assert link_email("Kontakt ham på shahi55@outlook.com.") == f"Kontakt ham på {link}."
    assert link_email("Kontakt: [shahi55@outlook.com](mailto:shahi55@outlook.com)") == f"Kontakt: {link}"
    assert link_email(f"Allerede lenke: {link}") == f"Allerede lenke: {link}"  # urørt
    assert "an email" in link_email("Email shahi55@outlook.com", english=True)
