import pytest

from app.agent import (
    REFUSAL,
    BudgetExceededError,
    DailyBudget,
    LLMUnavailableError,
    resolve_citations,
)
from app.cache import ResponseCache

from .conftest import FakeModel, FakeRetriever, make_hit

DOWN = RuntimeError("503 from provider")


def test_citations_are_renumbered_and_invented_ones_dropped():
    passages = [{"citation": c} for c in "ABC"]
    text, sources = resolve_citations("X [3]. Y [1, 3]. Z [9].", passages)
    assert text == "X [1]. Y [2][1]. Z."
    assert [(s["number"], s["citation"]) for s in sources] == [(1, "C"), (2, "A")]


async def test_answers_with_sources(make_agent):
    agent = make_agent(FakeModel("Social scoring is banned [1]."))
    result = await agent.ask("Is social scoring allowed?", "t")
    assert result["answer"] == "Social scoring is banned [1]."
    assert [s["citation"] for s in result["sources"]] == ["AI Act, Article 5(1)"]
    assert result["model_used"] == "primary"
    assert (result["input_tokens"], result["output_tokens"]) == (10, 5)
    assert not result["refused"]


@pytest.mark.parametrize(
    "reply", ["INSUFFICIENT_EVIDENCE", "Trust me, it is fine.", "It is fine [7]."]
)
async def test_refuses_without_a_valid_citation(make_agent, reply):
    result = await make_agent(FakeModel(reply)).ask("q", "t")
    assert result["refused"]
    assert result["answer"] == REFUSAL
    assert result["sources"] == []


@pytest.mark.parametrize("hits", [[], [make_hit(score=-30)]])
async def test_weak_evidence_is_refused_without_calling_the_model(make_agent, hits):
    model = FakeModel("Anything [1].")
    result = await make_agent(model, retriever=FakeRetriever(hits)).ask("q", "t")
    assert result["refused"]
    assert model.prompts == []


async def test_fallback_answers_when_primary_fails(make_agent):
    result = await make_agent(FakeModel(DOWN), FakeModel("Yes [1].")).ask("q", "t")
    assert result["model_used"] == "fallback"
    assert result["answer"] == "Yes [1]."


async def test_outage_is_neither_cached_nor_remembered(make_agent):
    model = FakeModel(DOWN, "Recovered [1].")
    agent = make_agent(model)
    with pytest.raises(LLMUnavailableError):
        await agent.ask("q", "t")
    result = await agent.ask("q", "t")
    assert result["answer"] == "Recovered [1]."
    assert not result["cached"]
    assert len(result["messages"]) == 2  # the failed turn left no trace


async def test_follow_up_is_rewritten_before_retrieval(make_agent):
    model = FakeModel(
        "Social scoring is banned [1].", "What is the fine for social scoring?", "7 % [1]."
    )
    retriever = FakeRetriever()
    agent = make_agent(model, retriever=retriever)
    await agent.ask("Is social scoring allowed?", "t")
    result = await agent.ask("And what is the fine?", "t")
    assert retriever.queries == [
        "Is social scoring allowed?",
        "What is the fine for social scoring?",
    ]
    assert "User: Is social scoring allowed?" in model.prompts[1]
    assert result["answer"] == "7 % [1]."
    assert result["input_tokens"] == 20  # rewrite + answer
    assert len(result["messages"]) == 4


async def test_threads_do_not_see_each_other(make_agent):
    model = FakeModel("Yes [1].")
    agent = make_agent(model)
    await agent.ask("first", "a")
    await agent.ask("second", "b")
    assert len(model.prompts) == 2  # a rewrite would have been a third call
    assert "first" not in model.prompts[1]


async def test_cached_answers_are_shared_and_still_recorded_in_the_thread(make_agent):
    model = FakeModel("Yes [1].")
    agent = make_agent(model)
    await agent.ask("Is it allowed?", "a")
    result = await agent.ask("is it ALLOWED?", "b")
    assert result["cached"]
    assert result["model_used"] == "cache"
    assert result["sources"][0]["citation"] == "AI Act, Article 5(1)"
    assert len(model.prompts) == 1
    assert [m.text for m in result["messages"]] == ["is it ALLOWED?", "Yes [1]."]


async def test_corpus_version_invalidates_the_cache(make_agent):
    cache = ResponseCache()
    await make_agent(FakeModel("Old [1]."), cache=cache, cache_namespace="v1").ask("q", "t")
    result = await make_agent(FakeModel("New [1]."), cache=cache, cache_namespace="v2").ask(
        "q", "t"
    )
    assert result["answer"] == "New [1]."


async def test_budget_stops_model_calls_but_not_cached_answers(make_agent):
    agent = make_agent(FakeModel("Yes [1]."), budget=DailyBudget(1))
    await agent.ask("q", "a")
    with pytest.raises(BudgetExceededError):
        await agent.ask("other", "b")
    assert (await agent.ask("q", "c"))["cached"]


async def test_model_output_is_filtered(make_agent):
    result = await make_agent(FakeModel("Write to a@b.com [1].")).ask("q", "t")
    assert result["answer"] == "Write to [EMAIL REDACTED] [1]."
