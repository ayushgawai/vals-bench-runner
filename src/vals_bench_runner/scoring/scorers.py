"""Scoring strategies for evaluating model outputs."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any


class ScoreType(Enum):
    EXACT_MATCH = "exact_match"
    CONTAINS = "contains"
    FUZZY = "fuzzy"
    LLM_JUDGE = "llm_judge"
    TOKEN_F1 = "token_f1"
    BLEU = "bleu"
    REGEX = "regex"


@dataclass
class ScoreResult:
    """Result of scoring a model output."""
    passed: bool
    score: float
    details: dict
    metric_name: str

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "score": self.score,
            "details": self.details,
            "metric_name": self.metric_name,
        }


class BaseScorer(ABC):
    """Abstract scorer."""

    metric_name: ScoreType

    @abstractmethod
    def score(self, output: str, expected: Any, **kwargs) -> ScoreResult:
        ...


class ExactMatchScorer(BaseScorer):
    """Exact string match."""

    metric_name = ScoreType.EXACT_MATCH

    def score(self, output: str, expected: Any, **kwargs) -> ScoreResult:
        normalize = kwargs.get("normalize", True)
        threshold = kwargs.get("threshold", 1.0)
        if normalize:
            output = output.strip().lower()
            expected = str(expected).strip().lower()
        passed = float(output == expected) >= threshold
        return ScoreResult(
            passed=passed,
            score=1.0 if output == expected else 0.0,
            details={"output": output, "expected": str(expected)},
            metric_name=self.metric_name.value,
        )


class ContainsScorer(BaseScorer):
    """Check if output contains expected substring."""

    metric_name = ScoreType.CONTAINS

    def score(self, output: str, expected: Any, **kwargs) -> ScoreResult:
        case_sensitive = kwargs.get("case_sensitive", False)
        threshold = kwargs.get("threshold", 1.0)
        needle = str(expected)
        haystack = output if case_sensitive else output.lower()
        needle = needle if case_sensitive else needle.lower()
        matched = needle in haystack
        score = 1.0 if matched else 0.0
        return ScoreResult(
            passed=score >= threshold,
            score=score,
            details={"matched": matched, "expected": str(expected)},
            metric_name=self.metric_name.value,
        )


class FuzzyScorer(BaseScorer):
    """Fuzzy string matching using difflib."""

    metric_name = ScoreType.FUZZY

    def score(self, output: str, expected: Any, **kwargs) -> ScoreResult:
        import difflib
        threshold = kwargs.get("threshold", 0.8)
        output_n = output.strip().lower()
        expected_n = str(expected).strip().lower()
        ratio = difflib.SequenceMatcher(None, output_n, expected_n).ratio()
        return ScoreResult(
            passed=ratio >= threshold,
            score=ratio,
            details={"similarity": ratio, "threshold": threshold},
            metric_name=self.metric_name.value,
        )


class TokenF1Scorer(BaseScorer):
    """Token-level F1 score."""

    metric_name = ScoreType.TOKEN_F1

    def score(self, output: str, expected: Any, **kwargs) -> ScoreResult:
        threshold = kwargs.get("threshold", 0.5)
        pred_tokens = set(output.lower().split())
        exp_tokens = set(str(expected).lower().split())
        if not pred_tokens and not exp_tokens:
            return ScoreResult(passed=True, score=1.0, details={}, metric_name=self.metric_name.value)
        if not pred_tokens or not exp_tokens:
            return ScoreResult(passed=False, score=0.0, details={}, metric_name=self.metric_name.value)
        tp = len(pred_tokens & exp_tokens)
        precision = tp / len(pred_tokens)
        recall = tp / len(exp_tokens)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return ScoreResult(
            passed=f1 >= threshold,
            score=f1,
            details={"precision": precision, "recall": recall, "f1": f1},
            metric_name=self.metric_name.value,
        )


class LLMJudgeScorer(BaseScorer):
    """LLM-as-judge scorer (uses a model to evaluate)."""

    metric_name = ScoreType.LLM_JUDGE

    JUDGE_PROMPT = """You are an expert evaluator. Given the task description, the model's output, and the expected answer, determine if the output is correct.
Task: {task}
Model Output: {output}
Expected Answer: {expected}
Rate the output on a scale of 0.0 to 1.0 where 1.0 is completely correct and 0.0 is completely wrong.
Respond with only a number between 0.0 and 1.0.
Score: """

    def __init__(self, judge_model: str = None):
        self.judge_model = judge_model or "mock-v1"
        self._registry = None

    def _get_registry(self):
        if self._registry is None:
            from vals_bench_runner.models.registry import ModelRegistry
            self._registry = ModelRegistry()
        return self._registry

    def score(self, output: str, expected: Any, task: str = "", **kwargs) -> ScoreResult:
        threshold = kwargs.get("threshold", 0.5)
        try:
            registry = self._get_registry()
            model = registry.get(self.judge_model)
            from vals_bench_runner.models.base import ModelRequest, Message
            prompt = self.JUDGE_PROMPT.format(
                task=task, output=output, expected=expected
            )
            request = ModelRequest(messages=[Message(role="user", content=prompt)])
            response = model.generate(request)
            score = float(response.content.strip())
            score = max(0.0, min(1.0, score))
        except Exception:
            score = 1.0 if output.strip() == str(expected).strip() else 0.0
        return ScoreResult(
            passed=score >= threshold,
            score=score,
            details={"judge_model": self.judge_model, "raw_score": score},
            metric_name=self.metric_name.value,
        )


SCORER_MAP = {
    ScoreType.EXACT_MATCH: ExactMatchScorer,
    ScoreType.CONTAINS: ContainsScorer,
    ScoreType.FUZZY: FuzzyScorer,
    ScoreType.TOKEN_F1: TokenF1Scorer,
    ScoreType.LLM_JUDGE: LLMJudgeScorer,
}


def get_scorer(metric: str) -> BaseScorer:
    """Get a scorer by metric name."""
    for st, cls in SCORER_MAP.items():
        if st.value == metric:
            return cls()
    raise ValueError(f"Unknown metric: {metric}. Available: {[s.value for s in ScoreType]}")
