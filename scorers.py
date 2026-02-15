"""PromptDiff scoring engines: semantic, structural, LLM-as-judge."""
import json
import os
from difflib import SequenceMatcher
from typing import Any, Optional


def semantic_score(actual: str, expected: str, use_embeddings: bool = False) -> float:
    """Semantic similarity via SequenceMatcher (free) or embeddings (pro)."""
    if use_embeddings:
        try:
            from sentence_transformers import SentenceTransformer, util
            model = SentenceTransformer("all-MiniLM-L6-v2")
            ea = model.encode(actual, convert_to_tensor=True)
            ee = model.encode(expected, convert_to_tensor=True)
            return max(0.0, float(util.cos_sim(ea, ee)[0][0]))
        except ImportError:
            pass  # fall back to SequenceMatcher
    return SequenceMatcher(None, actual.lower(), expected.lower()).ratio()


def _json_match(actual: Any, expected: Any) -> float:
    """Recursive JSON field matching score."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if not expected:
            return 1.0
        keys = set(expected.keys())
        hits = sum(1 for k in keys if k in actual and _json_match(actual[k], expected[k]) > 0.5)
        return hits / len(keys)
    if isinstance(expected, list) and isinstance(actual, list):
        if not expected:
            return 1.0
        return min(len(actual), len(expected)) / max(len(actual), len(expected), 1)
    return 1.0 if str(actual).strip() == str(expected).strip() else 0.0


def structural_score(actual: str, expected: str, mode: str = "auto") -> float:
    """Structural validation: json field match, exact match, or contains."""
    if mode == "auto":
        try:
            json.loads(expected)
            mode = "json"
        except (json.JSONDecodeError, TypeError):
            mode = "exact"
    if mode == "json":
        try:
            return _json_match(json.loads(actual), json.loads(expected))
        except (json.JSONDecodeError, TypeError):
            return 0.0
    if mode == "contains":
        return 1.0 if expected.strip() in actual else 0.0
    return 1.0 if actual.strip() == expected.strip() else 0.0


def judge_score(actual: str, expected: str, prompt_text: str = "") -> float:
    """LLM-as-judge via OpenAI. Returns -1 if no API key."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return -1.0
    import openai
    client = openai.OpenAI(api_key=api_key)
    msg = (f"Rate actual vs expected output 0-10. Reply ONLY a number.\n"
           f"Prompt: {prompt_text}\nExpected: {expected}\nActual: {actual}")
    resp = client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": msg}],
        max_tokens=5, temperature=0,
    )
    try:
        return float(resp.choices[0].message.content.strip()) / 10.0
    except (ValueError, IndexError):
        return 0.5


def compute_scores(actual: str, expected: str, prompt_text: str = "",
                   weights: Optional[dict] = None) -> dict:
    """Compute all three scores and weighted total."""
    w = weights or {"semantic": 0.4, "structural": 0.4, "judge": 0.2}
    sem = semantic_score(actual, expected)
    stru = structural_score(actual, expected)
    jdg = judge_score(actual, expected, prompt_text)
    if jdg < 0:
        total = sem * 0.5 + stru * 0.5
        return {"semantic": round(sem, 4), "structural": round(stru, 4), "judge": None, "total": round(total, 4)}
    total = sem * w["semantic"] + stru * w["structural"] + jdg * w["judge"]
    return {"semantic": round(sem, 4), "structural": round(stru, 4),
            "judge": round(jdg, 4), "total": round(total, 4)}


def detect_regression(baseline: list, current: list, threshold: float = 0.05) -> dict:
    """Compare baseline vs current scored results."""
    b_avg = sum(r["scores"]["total"] for r in baseline) / max(len(baseline), 1)
    c_avg = sum(r["scores"]["total"] for r in current) / max(len(current), 1)
    delta = c_avg - b_avg
    return {"baseline_avg": round(b_avg, 4), "current_avg": round(c_avg, 4),
            "delta": round(delta, 4), "regression": delta < -threshold,
            "passed": delta >= -threshold}
