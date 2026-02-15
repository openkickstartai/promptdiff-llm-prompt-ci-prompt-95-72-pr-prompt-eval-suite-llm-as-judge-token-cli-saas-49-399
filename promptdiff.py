#!/usr/bin/env python3
"""PromptDiff — LLM Prompt Regression Testing & Quality Gate Engine."""
import json
import os
import time
from pathlib import Path

import click
import yaml

from scorers import compute_scores, detect_regression


def call_llm(model: str, prompt: str) -> tuple:
    """Call OpenAI-compatible LLM. Returns (text, latency_ms, tokens)."""
    import openai
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    start = time.time()
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=1024,
    )
    latency = round((time.time() - start) * 1000, 1)
    text = resp.choices[0].message.content.strip()
    tokens = resp.usage.total_tokens if resp.usage else 0
    return text, latency, tokens


def render_prompt(template: str, variables: dict) -> str:
    """Replace {var} placeholders in prompt template."""
    result = template
    for k, v in variables.items():
        result = result.replace("{" + k + "}", str(v))
    return result


@click.group()
@click.version_option("0.1.0")
def cli():
    """PromptDiff — Prompt regression testing & quality gate for CI/CD."""


@cli.command()
@click.argument("suite_path")
@click.option("--output", "-o", default="promptdiff_results.json")
@click.option("--model", "-m", default=None)
def run(suite_path, output, model):
    """Run an eval suite and save scored results."""
    suite = yaml.safe_load(Path(suite_path).read_text())
    model = model or suite.get("model", "gpt-3.5-turbo")
    template = suite["prompt"]
    threshold = suite.get("threshold", 0.8)
    weights = suite.get("weights")
    results = []
    for i, case in enumerate(suite["cases"]):
        prompt_text = render_prompt(template, case.get("input", {}))
        if "actual" in case:
            actual, latency, tokens = case["actual"], 0, 0
        else:
            actual, latency, tokens = call_llm(model, prompt_text)
        scores = compute_scores(actual, case["expected"], prompt_text, weights)
        results.append({"case": i, "input": case.get("input", {}),
                        "expected": case["expected"], "actual": actual,
                        "scores": scores, "latency_ms": latency, "tokens": tokens})
        icon = "✅" if scores["total"] >= threshold else "❌"
        click.echo(f"  {icon} Case {i}: score={scores['total']:.3f}")
    avg = sum(r["scores"]["total"] for r in results) / max(len(results), 1)
    click.echo(f"\n📊 Average: {avg:.3f} | Threshold: {threshold}")
    Path(output).write_text(json.dumps(
        {"suite": suite.get("name", ""), "model": model, "results": results}, indent=2))
    click.echo(f"💾 Saved to {output}")


@cli.command()
@click.argument("baseline_path")
@click.argument("current_path")
@click.option("--threshold", "-t", default=0.05, type=float)
def gate(baseline_path, current_path, threshold):
    """Quality gate: exit 1 if regression detected."""
    baseline = json.loads(Path(baseline_path).read_text())["results"]
    current = json.loads(Path(current_path).read_text())["results"]
    result = detect_regression(baseline, current, threshold)
    click.echo(f"📊 Baseline: {result['baseline_avg']:.3f} → "
               f"Current: {result['current_avg']:.3f} (Δ{result['delta']:+.3f})")
    if result["passed"]:
        click.echo("✅ Quality gate PASSED")
        raise SystemExit(0)
    click.echo("❌ Quality gate FAILED — regression detected!")
    raise SystemExit(1)


@cli.command()
def init():
    """Create a sample eval suite YAML file."""
    sample = {
        "name": "my-extraction-eval", "model": "gpt-4o-mini",
        "prompt": "Extract name and age as JSON from: {text}",
        "threshold": 0.8,
        "cases": [
            {"input": {"text": "John is 30 years old"},
             "expected": '{"name": "John", "age": 30}',
             "actual": '{"name": "John", "age": 30}'},
            {"input": {"text": "Mary, aged 25, is an engineer"},
             "expected": '{"name": "Mary", "age": 25}',
             "actual": '{"name": "Mary", "age": 25}'},
        ],
    }
    Path("promptdiff.yaml").write_text(yaml.dump(sample, default_flow_style=False))
    click.echo("📝 Created promptdiff.yaml — run: python promptdiff.py run promptdiff.yaml")


if __name__ == "__main__":
    cli()
