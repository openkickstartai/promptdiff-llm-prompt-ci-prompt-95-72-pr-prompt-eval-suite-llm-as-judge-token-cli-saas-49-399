# PromptDiff — LLM Prompt Regression Testing & Quality Gate

> Catch prompt quality regressions in CI before your users do.

PromptDiff runs your eval suite on every PR that touches a prompt, scores outputs with **semantic similarity + structural validation + LLM-as-judge**, and blocks the merge if quality drops below your threshold.

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# 1. Generate sample eval suite
python promptdiff.py init

# 2. Run evals (with pre-filled actuals, no API key needed)
python promptdiff.py run promptdiff.yaml -o baseline.json

# 3. Quality gate — compare baseline vs current
python promptdiff.py gate baseline.json current.json
```

### YAML Eval Suite Format

```yaml
name: extraction-eval
model: gpt-4o-mini
prompt: "Extract name and age as JSON from: {text}"
threshold: 0.8
cases:
  - input: {text: "John is 30 years old"}
    expected: '{"name": "John", "age": 30}'
  - input: {text: "Mary, aged 25"}
    expected: '{"name": "Mary", "age": 25}'
```

## 📊 Why Pay for PromptDiff?

| Pain | Cost without PromptDiff | With PromptDiff |
|------|------------------------|------------------|
| Prompt regression ships to prod | $5K-50K incident cost | Caught in CI |
| Manual eval after model upgrade | 2-8 hours/engineer | 3 min automated |
| No visibility into quality drift | Blind until users complain | Dashboard + alerts |

## 💰 Pricing

| Feature | Free | Pro $49/mo | Team $149/mo | Enterprise $399/mo |
|---------|------|-----------|-------------|--------------------|
| Eval cases per suite | 20 | 500 | 2,000 | Unlimited |
| Scoring: Semantic (difflib) | ✅ | ✅ | ✅ | ✅ |
| Scoring: Structural/JSON | ✅ | ✅ | ✅ | ✅ |
| Scoring: LLM-as-Judge | ❌ | ✅ | ✅ | ✅ |
| Scoring: Embeddings (sentence-transformers) | ❌ | ✅ | ✅ | ✅ |
| CI quality gate | ✅ | ✅ | ✅ | ✅ |
| GitHub Action PR comments | ❌ | ✅ | ✅ | ✅ |
| Trend dashboard & Slack alerts | ❌ | ❌ | ✅ | ✅ |
| SSO / SAML / audit trail | ❌ | ❌ | ❌ | ✅ |
| Token cost & latency tracking | ✅ | ✅ | ✅ | ✅ |

## GitHub Actions Integration

```yaml
- name: PromptDiff Quality Gate
  run: |
    python promptdiff.py run eval.yaml -o current.json
    python promptdiff.py gate baseline.json current.json --threshold 0.05
```

## License

BSL 1.1 — Free for teams ≤5. Commercial license required for larger orgs.
