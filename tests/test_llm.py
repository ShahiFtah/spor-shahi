"""Tester at boten går videre til neste leverandør når en feiler."""

from types import SimpleNamespace

import pytest

from bot.llm import LLM, Provider


class RateLimitError(Exception):
    pass


def chunk(text=None, finish=None):
    delta = SimpleNamespace(content=text)
    return SimpleNamespace(model="fake", choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


class FakeCompletions:
    def __init__(self, fail=None, tokens=("Hei ", "fra modellen.")):
        self.fail, self.tokens, self.calls = fail, tokens, 0

    def create(self, **kwargs):
        self.calls += 1
        if self.fail:
            raise self.fail
        if kwargs["stream"]:
            return iter([chunk(t) for t in self.tokens] + [chunk(finish="stop")])
        message = SimpleNamespace(content="".join(self.tokens))
        return SimpleNamespace(model="fake", choices=[SimpleNamespace(message=message, finish_reason="stop")])


def provider(name, completions):
    return Provider(name=name, model="m", client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))


def test_forste_leverandor_brukes_hvis_den_virker():
    first, second = FakeCompletions(), FakeCompletions(tokens=("feil",))
    llm = LLM([provider("gemini", first), provider("openrouter", second)], log=lambda *_: None)
    assert "".join(llm.stream([])) == "Hei fra modellen."
    assert second.calls == 0


def test_neste_leverandor_brukes_hvis_den_forste_er_opptatt():
    first = FakeCompletions(fail=RateLimitError("429 quota"))
    second = FakeCompletions(tokens=("Svar ", "fra reserven."))
    llm = LLM([provider("gemini", first), provider("openrouter", second)], log=lambda *_: None)
    assert "".join(llm.stream([])) == "Svar fra reserven."
    assert llm.complete([]) == "Svar fra reserven."


def test_feil_fra_alle_leverandorer_sendes_videre():
    llm = LLM(
        [provider("a", FakeCompletions(fail=RateLimitError("a"))), provider("b", FakeCompletions(fail=RateLimitError("b")))],
        log=lambda *_: None,
    )
    with pytest.raises(RateLimitError):
        list(llm.stream([]))


def test_flere_gemini_modeller_i_rekkefolge(monkeypatch):
    from bot.llm import providers_from_env

    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "y")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    names = [(p.name, p.model) for p in providers_from_env()]
    assert names[0] == ("gemini", "gemini-3.1-flash-lite")
    assert [n for n, _ in names].count("gemini") >= 2  # reserve hvis én er utfaset
    assert names[-1][0] == "openrouter"  # OpenRouter til slutt
