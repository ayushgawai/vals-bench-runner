"""Tests for scorers."""

import pytest
from vals_bench_runner.scoring.scorers import (
    ExactMatchScorer,
    ContainsScorer,
    FuzzyScorer,
    TokenF1Scorer,
    LLMJudgeScorer,
    get_scorer,
)


class TestExactMatchScorer:
    def test_exact_match_pass(self):
        s = ExactMatchScorer()
        r = s.score("hello", "hello")
        assert r.passed
        assert r.score == 1.0

    def test_exact_match_fail(self):
        s = ExactMatchScorer()
        r = s.score("hello", "world")
        assert not r.passed
        assert r.score == 0.0

    def test_normalized(self):
        s = ExactMatchScorer()
        r = s.score("  HELLO  ", "hello")
        assert r.passed


class TestContainsScorer:
    def test_contains_pass(self):
        s = ContainsScorer()
        r = s.score("The capital of France is Paris", "Paris")
        assert r.passed
        assert r.score == 1.0

    def test_contains_fail(self):
        s = ContainsScorer()
        r = s.score("Hello world", "foo")
        assert not r.passed

    def test_case_insensitive(self):
        s = ContainsScorer()
        r = s.score("PARIS", "paris")
        assert r.passed


class TestFuzzyScorer:
    def test_exact(self):
        s = FuzzyScorer()
        r = s.score("hello", "hello")
        assert r.score == 1.0
        assert r.passed

    def test_similar(self):
        s = FuzzyScorer()
        r = s.score("hello world", "hello")
        assert r.score > 0.0


class TestTokenF1Scorer:
    def test_perfect(self):
        s = TokenF1Scorer()
        r = s.score("the cat sat on the mat", "the cat sat on the mat")
        assert r.score == 1.0
        assert r.passed

    def test_no_overlap(self):
        s = TokenF1Scorer()
        r = s.score("hello world", "foo bar")
        assert r.score == 0.0
        assert not r.passed

    def test_partial(self):
        s = TokenF1Scorer()
        r = s.score("the cat", "the dog")
        assert 0.0 < r.score < 1.0


class TestScorerRegistry:
    def test_get_existing(self):
        s = get_scorer("exact_match")
        assert isinstance(s, ExactMatchScorer)

    def test_get_unknown(self):
        with pytest.raises(ValueError):
            get_scorer("nonexistent_metric")
