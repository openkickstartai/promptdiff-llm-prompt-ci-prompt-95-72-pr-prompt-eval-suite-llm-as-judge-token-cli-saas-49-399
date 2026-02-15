"""PromptDiff test suite — 15 test cases covering scoring, regression, and CLI."""
import json
import yaml
import pytest
from click.testing import CliRunner
from scorers import semantic_score, structural_score, compute_scores, detect_regression
from promptdiff import cli, render_prompt


class TestSemanticScore:
    def test_identical(self):
        assert semantic_score("hello world", "hello world") == 1.0

    def test_similar(self):
        s = semantic_score("The cat sat on the mat", "The cat is sitting on the mat")
        assert 0.5 < s < 1.0

    def test_different(self):
        assert semantic_score("abc", "xyz") < 0.5


class TestStructuralScore:
    def test_json_exact(self):
        assert structural_score('{"name": "John", "age": 30}',
                                '{"name": "John", "age": 30}') == 1.0

    def test_json_partial(self):
        s = structural_score('{"name": "John", "age": 99}',
                             '{"name": "John", "age": 30}')
        assert s == 0.5  # 1 of 2 fields match

    def test_json_invalid_actual(self):
        assert structural_score("not json", '{"name": "John"}') == 0.0

    def test_exact_mode(self):
        assert structural_score("hello", "hello", mode="exact") == 1.0
        assert structural_score("hello", "world", mode="exact") == 0.0

    def test_contains_mode(self):
        assert structural_score("the answer is 42 ok", "42", mode="contains") == 1.0
        assert structural_score("no match", "42", mode="contains") == 0.0


class TestComputeScores:
    def test_perfect_match(self):
        scores = compute_scores("hello", "hello")
        assert scores["total"] >= 0.9
        assert scores["semantic"] == 1.0

    def test_no_match(self):
        scores = compute_scores("completely wrong answer", '{"x": 1}')
        assert scores["total"] < 0.5

    def test_judge_skipped_without_key(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        scores = compute_scores("hello", "hello")
        assert scores["judge"] is None
        assert scores["total"] > 0


class TestDetectRegression:
    def test_no_regression(self):
        b = [{"scores": {"total": 0.90}}]
        c = [{"scores": {"total": 0.88}}]
        assert detect_regression(b, c, 0.05)["passed"] is True

    def test_regression_detected(self):
        b = [{"scores": {"total": 0.95}}]
        c = [{"scores": {"total": 0.72}}]
        r = detect_regression(b, c, 0.05)
        assert r["passed"] is False
        assert r["regression"] is True
        assert r["delta"] == pytest.approx(-0.23, abs=0.01)

    def test_improvement_passes(self):
        b = [{"scores": {"total": 0.70}}]
        c = [{"scores": {"total": 0.90}}]
        r = detect_regression(b, c)
        assert r["passed"] is True and r["delta"] > 0


class TestRenderPrompt:
    def test_single_var(self):
        assert render_prompt("Hello {name}", {"name": "World"}) == "Hello World"

    def test_multi_vars(self):
        assert render_prompt("{a}+{b}", {"a": "X", "b": "Y"}) == "X+Y"


class TestCLI:
    def test_init(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        r = CliRunner().invoke(cli, ["init"])
        assert r.exit_code == 0
        assert (tmp_path / "promptdiff.yaml").exists()

    def test_gate_pass(self, tmp_path):
        for name, score in [("b.json", 0.90), ("c.json", 0.88)]:
            (tmp_path / name).write_text(json.dumps({"results": [{"scores": {"total": score}}]}))
        r = CliRunner().invoke(cli, ["gate", str(tmp_path / "b.json"), str(tmp_path / "c.json")])
        assert r.exit_code == 0 and "PASSED" in r.output

    def test_gate_fail(self, tmp_path):
        for name, score in [("b.json", 0.95), ("c.json", 0.72)]:
            (tmp_path / name).write_text(json.dumps({"results": [{"scores": {"total": score}}]}))
        r = CliRunner().invoke(cli, ["gate", str(tmp_path / "b.json"), str(tmp_path / "c.json")])
        assert r.exit_code == 1 and "FAILED" in r.output

    def test_run_offline(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        suite = {"name": "t", "prompt": "Extract: {text}", "threshold": 0.8,
                 "cases": [{"input": {"text": "John 30"},
                            "expected": '{"name":"John","age":30}',
                            "actual": '{"name":"John","age":30}'}]}
        (tmp_path / "s.yaml").write_text(yaml.dump(suite))
        r = CliRunner().invoke(cli, ["run", str(tmp_path / "s.yaml"), "-o", str(tmp_path / "o.json")])
        assert r.exit_code == 0
        data = json.loads((tmp_path / "o.json").read_text())
        assert data["results"][0]["scores"]["total"] >= 0.9
