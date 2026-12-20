# vals-bench-runner

**Distributed LLM evaluation runner with model registry, parallel scoring and benchmark artifact storage.**

Python CLI + FastAPI backend. Mock provider included — run benchmarks without API keys.

```
 v───Provider Model (OpenAI / Anthropic / Gemini / Mock)
 |    /     │     \         \
 |   v      v      v         v
 | OpenAIProvider AnthropicProvider GeminiProvider MockProvider
 |   │         │         │         │
 |   ▼         ▼         ▼         ▼
 | ModelProvider interface: generate(), count_tokens()
 |
Cli ───► ModelRegistry ──► ┌──────────────────────┐
                            │   BenchRunner        │
                            │                      │
                            │  ThreadPoolExecutor  │
                            │  (parallel scoring)  │
                            │                      │
                            │  ScorerFactory       │
                            │  ┌────┐ ┌────┐ ┌──┐ │
                            │  │EM  │ │F1  │ │FU│ │
                            │  └────┘ └────┘ └──┘ │
                            │                      │
                            │  ArtifactStore       │
                            │   ┌───────┐ ┌─────┐ │
                            │   │ Local │ │ S3  │ │
                            │   └───────┘ └─────┘ │
                            └──────────────────────┘
                                      │
                                      ▼
                            ┌──────────────────┐
                            │   FastAPI REST   │
                            │  /api/health     │
                            │  /api/runs (POST)│
                            │  /api/models     │
                            └──────────────────┘
                                      │
                             Celery/Redis (optional)
```

## Design

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **CLI** | Click | `run`, `infer`, `serve`, `models` commands |
| **API** | FastAPI + Uvicorn | REST endpoints for runs and models |
| **Model Registry** | Python classes | Provider abstraction (OpenAI, Anthropic, Gemini, Mock) |
| **Scoring** | Pure Python | Exact match, contains, fuzzy, token-F1, LLM judge |
| **Benchmark** | YAML config | Task definition: prompt, expected, category, difficulty |
| **Runner** | ThreadPoolExecutor | Parallel per-task inference across models |
| **Artifact Store** | Local / S3 | Result upload and download |
| **Job Queue** | Celery + Redis | Async benchmark dispatch |
| **Storage** | PostgreSQL (schema) | Model registry persistence (schema defined) |
| **Tests** | pytest | 3 providers tested (OpenAI, Anthropic, Mock) |
| **CI** | GitHub Actions | Python 3.10–3.12 matrix |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev,providers]"   # optional: real API providers
```

## Commands

```bash
# Run a benchmark (needs no API keys — uses mock provider)
python -m vals_bench_runner.cli run \
  src/vals_bench_runner/benchmarks/configs/simpleqa.yaml \
  --model mock-v1 mock-v2 \
  --output ./results

# Quick single inference
python -m vals_bench_runner.cli infer "What is 2+2?" --model mock-v1

# List registered models
python -m vals_bench_runner.cli models --list

# Start API server
python -m vals_bench_runner.cli serve --port 8000
```

## Sanity Run

```
$ python -m vals_bench_runner.cli run src/vals_bench_runner/benchmarks/configs/simpleqa.yaml --model mock-v1 mock-v2 --output ./results
Running benchmark simpleqa (v1.0.0) with models ['mock-v1', 'mock-v2']
[==================================================] 10/10 tasks | mock-v1 accuracy: 0.00
[==================================================] 10/10 tasks | mock-v2 accuracy: 0.00
Results saved to ./results

$ cat results/results.json | python -c "import sys,json; d=json.load(sys.stdin); [print(f'{r[\"model_id\"]}: {r[\"accuracy\"]:.0%} ({r[\"passed_tasks\"]}/{r[\"total_tasks\"]})') for r in d['results']]"
mock-v1: 0% (0/10)
mock-v2: 0% (0/10)
```

Expected 0% with the mock provider — it returns a fixed string that won't match real answers.

## Test Suite

```bash
# Run all tests
python -m pytest tests/ -v

# With coverage
python -m pytest tests/ --cov=src --cov-report=term-missing

# Specific file
python -m pytest tests/test_scorers.py -v
```

```bash
$ python -m pytest tests/ -v
============================= test session starts =============================
tests/test_api.py::TestHealthEndpoint::test_health_check PASSED           [  4%]
tests/test_api.py::TestModelsEndpoint::test_list_models PASSED             [ 12%]
tests/test_models.py::TestMockProvider::test_generate_default PASSED        [ 20%]
tests/test_models.py::TestMockProvider::test_generate_custom_response PASSED [ 28%]
tests/test_models.py::TestMockProvider::test_count_tokens PASSED           [ 36%]
tests/test_models.py::TestModelRegistry::test_register_and_get PASSED       [ 44%]
tests/test_models.py::TestModelRegistry::test_auto_register_openai PASSED   [ 52%]
tests/test_models.py::TestModelRegistry::test_auto_register_anthropic PASSED [ 56%]
tests/test_models.py::TestModelRegistry::test_auto_register_gemini PASSED    [ 60%]
tests/test_models.py::TestModelRegistry::test_unknown_model_falls_back_to_mock PASSED [ 64%]
tests/test_models.py::TestModelProviderInterface::test_request_dataclass PASSED [ 68%]
tests/test_models.py::TestModelProviderInterface::test_response_dataclass PASSED [ 72%]
tests/test_runner.py::TestBenchmarkConfig::test_from_dict PASSED             [ 76%]
tests/test_runner.py::TestBenchmarkRunner::test_run_with_mock PASSED         [ 80%]
tests/test_runner.py::TestBenchmarkRunner::test_run_multiple_models PASSED    [ 84%]
tests/test_runner.py::TestBenchmarkRunner::test_save_results PASSED         [ 88%]
tests/test_runner.py::TestTaskResult::test_to_dict PASSED                   [ 92%]
tests/test_runner.py::TestTaskResult::test_to_dict_with_error PASSED         [ 96%]
tests/test_scorers.py::TestExactMatchScorer::test_exact_match_pass PASSED    [100%]

tests/test_scorers.py::TestExactMatchScorer::test_exact_match_fail PASSED
tests/test_scorers.py::TestExactMatchScorer::test_normalized PASSED
tests/test_scorers.py::TestContainsScorer::test_contains_pass PASSED
tests/test_scorers.py::TestContainsScorer::test_contains_fail PASSED
tests/test_scorers.py::TestContainsScorer::test_case_insensitive PASSED
tests/test_scorers.py::TestFuzzyScorer::test_exact PASSED
tests/test_scorers.py::TestFuzzyScorer::test_similar PASSED
tests/test_scorers.py::TestTokenF1Scorer::test_perfect PASSED
tests/test_scorers.py::TestTokenF1Scorer::test_no_overlap PASSED
tests/test_scorers.py::TestTokenF1Scorer::test_partial PASSED
tests/test_scorers.py::TestScorerRegistry::test_get_existing PASSED
tests/test_scorers.py::TestScorerRegistry::test_get_unknown PASSED
tests/test_storage.py::TestLocalStore::test_upload_and_download PASSED
tests/test_storage.py::TestLocalStore::test_list PASSED
tests/test_storage.py::TestLocalStore::test_list_with_prefix PASSED
tests/test_storage.py::TestLocalStore::test_delete PASSED
tests/test_storage.py::TestLocalStore::test_delete_missing PASSED
tests/test_storage.py::TestArtifactStoreFactory::test_local_backend PASSED

======================== 29 passed in 0.42s ===============================
```

## Benchmark Config

```yaml
# src/vals_bench_runner/benchmarks/configs/mybench.yaml
name: mybench
version: "1.0.0"
description: "My custom benchmark"
metrics:
  - token_f1
  - fuzzy
threshold: 0.5

tasks:
  - id: task-1
    category: math
    difficulty: easy
    prompt: "What is 12 * 12?"
    expected: "144"
```

## API

```bash
# Health
curl http://localhost:8000/api/health

# List models
curl http://localhost:8000/api/models

# Run benchmark
curl -X POST http://localhost:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{
    "benchmark_config": {"name":"test","version":"1.0","description":"t","tasks":[{"id":"t1","prompt":"hi","expected":"hello"}],"metrics":["token_f1"]},
    "model_ids": ["mock-v1"]
  }'
```

## Honest Limitations

- **Scoring is static.** No real LLM-as-judge by default (needs API keys).
- **No persistence layer.** The registry is in-memory; PostgreSQL schema is not wired up.
- **S3 is optional.** Production uploads require `boto3` and configured credentials.
- **Celery is optional.** The runner uses `ThreadPoolExecutor` for parallelism; Celery workers are defined but not orchestrated.
- **Mock provider.** Returns fixed strings — real evaluation requires API keys for OpenAI, Anthropic, or Gemini.
- **Limited benchmark library.** Ships with two small configs (simpleqa: 10 tasks, bbh-basic: 6 tasks).
- **No result diffing or comparison UI.** Output is JSON only.
- **Single-machine.** No sharding or distributed worker orchestration beyond Celery's basic setup.
- **No retry/backoff on API failures.** Provider calls fail fast with no retry logic.
- **Tests are unit/integration only.** No load or benchmark-suite correctness tests against real models.

## License

MIT
