from __future__ import annotations

import pytest

from router.analyzer import ComplexityAnalyzer


@pytest.fixture(scope="module")
def analyzer() -> ComplexityAnalyzer:
    return ComplexityAnalyzer()


def test_simple_prompt_scores_low(analyzer: ComplexityAnalyzer) -> None:
    result = analyzer.score("What is the capital of France?")
    assert result["score"] < 0.55
    assert result["reasoning_hits"] == 0
    assert result["simple_hits"] >= 1
    assert 0.0 <= result["entropy"] <= 1.0


def test_complex_prompt_scores_high(analyzer: ComplexityAnalyzer) -> None:
    result = analyzer.score(
        "Prove that the square root of 2 is irrational. Derive the "
        "contradiction step-by-step and analyze why the assumption of a "
        "rational root must be false."
    )
    assert result["score"] >= 0.55
    assert result["reasoning_hits"] >= 3
    assert result["tokens"] > 10


def test_empty_prompt(analyzer: ComplexityAnalyzer) -> None:
    assert analyzer.score("") == {
        "score": 0.0,
        "entropy": 0.0,
        "tokens": 0,
        "reasoning_hits": 0,
        "simple_hits": 0,
        "length_score": 0.0,
        "cue_score": 0.0,
    }


def test_entropy_is_lower_for_repeated_text(analyzer: ComplexityAnalyzer) -> None:
    repeated = analyzer.score("hello " * 100)
    varied = analyzer.score(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    )
    assert repeated["entropy"] < varied["entropy"]
    assert repeated["score"] < varied["score"]


def test_length_is_capped(analyzer: ComplexityAnalyzer) -> None:
    result = analyzer.score("word " * 2000)
    assert result["length_score"] == 1.0


def test_cue_counts(analyzer: ComplexityAnalyzer) -> None:
    result = analyzer.score("Prove it, derive it, and analyze the result.")
    assert result["reasoning_hits"] >= 3
    result = analyzer.score("Hi, what is this? Show me.")
    assert result["simple_hits"] >= 3


def test_token_count(analyzer: ComplexityAnalyzer) -> None:
    text = "The quick brown fox jumps over the lazy dog."
    assert analyzer.count_tokens(text) == analyzer.score(text)["tokens"]
    assert analyzer.count_tokens(text) > 0


def test_invalid_weights() -> None:
    with pytest.raises(ValueError):
        ComplexityAnalyzer(weight_entropy=0.5, weight_length=0.5, weight_cues=0.5)
