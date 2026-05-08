# CSE/DSC 234 Project 1

This repository contains our Project 1 implementation for RAG and Context Engineering over the RapidFire AI documentation corpus.

## Repository Layout

- `main.py`: final deterministic pipeline for Section 5.2
- `run_experiments.py`: RapidFire multi-config experiment runner for Section 5.3
- `golden-qa-pairs.json`: our team-created golden Q&A pairs
- `validation-set-golden-qa-pairs.json`: released validation set
- `Metrics/`: released evaluation scripts and judge prompt
- `sourcedocs/`: documentation corpus used as the knowledge base
- `logs/`: experiment artifacts, metrics, and summaries

## Environment Setup

Recommended baseline setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If RapidFire experiments are needed, also install and initialize RapidFire AI:

```bash
pip install rapidfireai
rapidfireai init --evals
```

If RapidFire's dashboard is desired, start the server separately:

```bash
rapidfireai start
```

## Final Pipeline

The required submission entrypoint is:

```bash
python3 main.py --input input.json --output output.json
```

Input format:

```json
[
  {
    "question_id": 1,
    "question": "..."
  }
]
```

Output format:

```json
[
  {
    "question_id": 1,
    "answer": "...",
    "retrieved_context": "...",
    "sources": [
      {"file": "configs.rst", "lines": [1, 24]}
    ]
  }
]
```

Notes:

- `retrieved_context` must not be empty, or faithfulness will score poorly.
- `sources` must use `file + inclusive line range`.
- `main.py` currently runs end to end even without an LLM API key.
- If `OPENAI_API_KEY` is set, `main.py` will use an OpenAI-compatible chat model for answer generation.

Optional generation environment variables for `main.py`:

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...
export OPENAI_MODEL=gpt-4o-mini
```

## Running Experiments

Start the RapidFire eval service first, then run the experiment from a separate shell in the `cse234` conda env:

```bash
conda activate cse234
rapidfireai start
```

```bash
conda activate cse234
export OPENAI_API_KEY="$(cat ~/api-key.txt)"
python3 run_experiments.py \
  --generator-model api-gpt-oss-120b \
  --judge-model claude-sonnet-4-6 \
  --experiment-name p1-bm25-rerank-parity-$(date +%Y%m%d-%H%M) \
  --results-json logs/rapidfire_bm25_rerank_parity_results.json
```

What `run_experiments.py` currently varies:

- sparse BM25 retrieval
- dense MiniLM retrieval
- dense BGE retrieval
- BM25 + dense hybrid retrieval
- reranker on/off for each retriever

The `bm25-rerank` config uses the same retrieval/context/source path as `main.py`, so it can be compared directly against manual `main.py` evaluation. The script prepares 8 configs and writes a summary JSON to:

```bash
logs/rapidfire_results.json
```

RapidFire artifacts are written under:

```bash
logs/rapidfire_experiments/
```

## Evaluation

Retrieval evaluation:

```bash
python3 Metrics/evaluate_retrieval.py \
  --output output.json \
  --validation validation-set-golden-qa-pairs.json
```

LLM-as-judge evaluation:

```bash
export OPENAI_API_KEY=...
python3 Metrics/run_judge.py \
  --output output.json \
  --validation validation-set-golden-qa-pairs.json
```

For TritonAI judging:

```bash
export OPENAI_API_KEY="$(cat ~/api-key.txt)"
python3 Metrics/run_judge.py \
  --output output.json \
  --validation validation-set-golden-qa-pairs.json \
  --base-url https://tritonai-api.ucsd.edu/v1 \
  --model <triton-chat-model>
```

## Suggested Workflow

1. Run `main.py` on the released validation set and confirm output format is correct.
2. Run retrieval and judge evaluation scripts to get a baseline.
3. Run `run_experiments.py` to compare multiple RAG configs.
4. Inspect the best config from RapidFire results and compare retrieval and generation metrics.
5. Port the best-performing design choices back into `main.py`.
6. Re-run `main.py` and evaluation scripts on the released validation set.
7. Save logs, metrics, final output JSON, report PDF, and repo history for submission.

## Deliverables Reminder

The final repo should include at least:

- `main.py`
- `README.md`
- `golden-qa-pairs.json`
- released-validation output JSON produced by the final pipeline
- project report PDF
- `logs/` with RapidFire logs and metrics

## Current Status

- `main.py` exists and runs locally as a baseline pipeline
- `run_experiments.py` exists as a RapidFire experiment scaffold
- README now documents the expected workflow
- The next main task is to run experiments, identify the best config, and update `main.py` accordingly
