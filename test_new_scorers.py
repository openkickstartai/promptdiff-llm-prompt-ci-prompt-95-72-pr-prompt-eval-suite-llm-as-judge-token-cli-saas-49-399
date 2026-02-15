"""Tests for llm_judge_score, structured_validation_score, composite_score."""
import json
import pytest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from scorers import (
    composite_score,
    llm_judge_score,
    structured_validation_score,
)


# ---------------------------------------------------------------------------
# Mock OpenAI client helpers
# ---------------------------------------------------------------------------

def _make_mock_client(content: str, raise_exc: Optional[Exception] = None):
    """Build a mock that quacks like openai.OpenAI().chat.completions."""

    class _MockClient:
        def __init__(self):
            self.chat = self
            self.completions = self
            self._content = content
            self._raise = raise_exc

        def create(self, **kwargs):
            if self._raise:
                raise self._raise
            msg = SimpleNamespace(content=self._content)
            choice = SimpleNamespace(message=msg)
            usage = SimpleNamespace(total_tokens=42)
            return SimpleNamespace(choices=[choice], usage=usage)

    return _MockClient()


# ===================================================================
# llm_judge_score
# ===================================================================

class TestLlmJudgeScore:
    """Tests for the LLM-as-judge scorer."""

    def test_valid_json_response(self):
        """LLM returns well-formed JSON → score and reasoning extracted."""
        mock = _make_mock_client('{"score": 0.85, "reasoning": "Good match"}')
        result = llm_judge_score(
            prompt="Summarize this",
            expected_output="A short summary",
            actual_output="A brief summary",
            client=mock,
        )
        assert result["score"] == 0.85
        assert result["reasoning"] == "Good match"

    def test_score_clamped_above_1(self):
        """Score > 1.0 is clamped to 1.0."""
        mock = _make_mock_client('{"score": 1.5, "reasoning": "over"}')
        result = llm_judge_score("p", "e", "a", client=mock)
        assert result["score"] == 1.0

    def test_score_clamped_below_0(self):
        """Negative score is clamped to 0.0."""
        mock = _make_mock_client('{"score": -0.3, "reasoning": "bad"}')
        result = llm_judge_score("p", "e", "a", client=mock)
        assert result["score"] == 0.0

    def test_regex_fallback_on_invalid_json(self):
        """Malformed JSON but extractable score → regex fallback works."""
        mock = _make_mock_client('Sure! score: 0.72, the output is decent')
        result = llm_judge_score("p", "e", "a", client=mock)
        assert result["score"] == 0.72
        assert "reasoning" in result

    def test_unparseable_response(self):
        """Completely unparseable response → score is None with error."""
        mock = _make_mock_client('I cannot evaluate this.')
        result = llm_judge_score("p", "e", "a", client=mock)
        assert result["score"] is None
        assert "error" in result

    def test_api_error_returns_error_dict(self):
        """API exception → graceful error dict, no raised exception."""
        mock = _make_mock_client("", raise_exc=ConnectionError("timeout"))
        result = llm_judge_score("p", "e", "a", client=mock)
        assert result["score"] is None
        assert "timeout" in result["error"]

    def test_custom_rubric_is_used(self):
        """Custom rubric string is forwarded to the judge prompt."""
        captured: Dict[str, Any] = {}

        class _SpyClient:
            def __init__(self):
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                captured["messages"] = kwargs["messages"]
                msg = SimpleNamespace(content='{"score": 0.5, "reasoning": "ok"}')
                choice = SimpleNamespace(message=msg)
                return SimpleNamespace(choices=[choice], usage=None)

        llm_judge_score("p", "e", "a", rubric="Be strict.", client=_SpyClient())
        prompt_text = captured["messages"][0]["content"]
        assert "Be strict." in prompt_text

    def test_custom_model_is_forwarded(self):
        """Model parameter is passed through to API call."""
        captured: Dict[str, Any] = {}

        class _SpyClient:
            def __init__(self):
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                captured["model"] = kwargs["model"]
                msg = SimpleNamespace(content='{"score": 0.9, "reasoning": "ok"}')
                choice = SimpleNamespace(message=msg)
                return SimpleNamespace(choices=[choice], usage=None)

        llm_judge_score("p", "e", "a", model="gpt-4", client=_SpyClient())
        assert captured["model"] == "gpt-4"

    def test_json_with_markdown_fencing_regex_fallback(self):
        """LLM wraps JSON in markdown → regex fallback extracts score."""
        mock = _make_mock_client('```json\n{"score": 0.6, "reasoning": "ok"}\n```')
        result = llm_judge_score("p", "e", "a", client=mock)
        # Might parse or might regex — either way we should get a score
        assert result["score"] is not None
        assert abs(result["score"] - 0.6) < 0.01


# ===================================================================
# structured_validation_score
# ===================================================================

class TestStructuredValidationScore:
    """Tests for schema-based structural validation."""

    # --- json_schema mode ---
    def test_json_schema_pass(self):
        output = '{"name": "Alice", "age": 30}'
        schema = {"json_schema": {"name": "string", "age": "integer"}}
        assert structured_validation_score(output, schema) == 1.0

    def test_json_schema_missing_key(self):
        output = '{"name": "Alice"}'
        schema = {"json_schema": {"name": "string", "age": "integer"}}
        assert structured_validation_score(output, schema) == 0.0

    def test_json_schema_wrong_type(self):
        output = '{"name": "Alice", "age": "thirty"}'
        schema = {"json_schema": {"name": "string", "age": "integer"}}
        assert structured_validation_score(output, schema) == 0.0

    def test_json_schema_invalid_json(self):
        output = 'not json at all'
        schema = {"json_schema": {"name": "string"}}
        assert structured_validation_score(output, schema) == 0.0

    def test_json_schema_with_python_types(self):
        output = '{"active": true, "tags": ["a", "b"]}'
        schema = {"json_schema": {"active": "bool", "tags": "list"}}
        assert structured_validation_score(output, schema) == 1.0

    def test_json_schema_number_accepts_int_and_float(self):
        output = '{"val": 3.14}'
        schema = {"json_schema": {"val": "number"}}
        assert structured_validation_score(output, schema) == 1.0

        output_int = '{"val": 42}'
        assert structured_validation_score(output_int, schema) == 1.0

    # --- regex mode ---
    def test_regex_match(self):
        assert structured_validation_score(
            "Order ID: ORD-12345", {"regex": r"ORD-\d{5}"}
        ) == 1.0

    def test_regex_no_match(self):
        assert structured_validation_score(
            "No order here", {"regex": r"ORD-\d{5}"}
        ) == 0.0

    # --- contains_all mode ---
    def test_contains_all_pass(self):
        assert structured_validation_score(
            "The quick brown fox jumps",
            {"contains_all": ["quick", "fox", "jumps"]},
        ) == 1.0

    def test_contains_all_missing_one(self):
        assert structured_validation_score(
            "The quick brown fox",
            {"contains_all": ["quick", "fox", "jumps"]},
        ) == 0.0

    def test_contains_all_empty_list(self):
        assert structured_validation_score("anything", {"contains_all": []}) == 1.0

    # --- edge cases ---
    def test_empty_schema_returns_zero(self):
        assert structured_validation_score("anything", {}) == 0.0


# ===================================================================
# composite_score
# ===================================================================

class TestCompositeScore:
    """Tests for weighted score aggregation."""

    def test_equal_scores(self):
        scores = {"semantic": 0.8, "llm_judge": 0.8, "structural": 0.8}
        assert composite_score(scores) == 0.8

    def test_custom_weights(self):
        scores = {"semantic": 1.0, "structural": 0.0}
        result = composite_score(scores, weights={"semantic": 1.0, "structural": 1.0})
        assert result == 0.5

    def test_skips_none_and_renormalizes(self):
        scores = {"semantic": 0.8, "llm_judge": None, "structural": 0.6}
        result = composite_score(scores)
        # semantic weight=0.4, structural weight=0.2
        # (0.8*0.4 + 0.6*0.2) / (0.4+0.2) = (0.32+0.12)/0.6 = 0.7333
        assert abs(result - 0.7333) < 0.001

    def test_all_none_returns_zero(self):
        scores = {"semantic": None, "llm_judge": None, "structural": None}
        assert composite_score(scores) == 0.0

    def test_single_score(self):
        scores = {"semantic": 0.9}
        assert composite_score(scores) == 0.9

    def test_unknown_key_gets_default_weight_1(self):
        scores = {"custom_scorer": 0.7}
        result = composite_score(scores)
        assert result == 0.7

    def test_perfect_scores_equal_one(self):
        scores = {"semantic": 1.0, "llm_judge": 1.0, "structural": 1.0}
        assert composite_score(scores) == 1.0

    def test_zero_scores_equal_zero(self):
        scores = {"semantic": 0.0, "llm_judge": 0.0, "structural": 0.0}
        assert composite_score(scores) == 0.0


# ===================================================================
# Import smoke test
# ===================================================================

def test_import_smoke():
    """Ensure all three functions are importable without side effects."""
    from scorers import llm_judge_score, structured_validation_score, composite_score
    assert callable(llm_judge_score)
    assert callable(structured_validation_score)
    assert callable(composite_score)
