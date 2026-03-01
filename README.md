# Synthetic SFT Data Generator

General-purpose Python CLI tool for generating synthetic supervised fine-tuning (SFT) data from domain corpora using local OpenAI-compatible inference servers (vLLM, Ollama, llama.cpp).

## Features

- Streams large JSON/JSONL domain datasets.
- Supports configurable text-field extraction for variable JSON structures.
- Generates multiple task types per chunk: `qa`, `instruct`, `summary`, `reasoning`.
- Uses async concurrency for fast generation at scale.
- Applies quality filtering and MinHash-based near-duplicate removal.
- Writes SFT datasets in multiple formats:
  - `alpaca`
  - `sharegpt`
  - `openai_chat`
- Includes checkpoint save/resume for long-running jobs.
- Includes CLI utilities for config validation, dataset stats, and format conversion.

## Project Layout

```text
synthetic-data-generator/
├── configs/
│   └── default.yaml
├── prompts/
│   ├── qa.j2
│   ├── instruct.j2
│   ├── summary.j2
│   └── reasoning.j2
├── src/
│   ├── main.py
│   ├── config.py
│   ├── loader.py
│   ├── chunker.py
│   ├── client.py
│   ├── prompt_manager.py
│   ├── parser.py
│   ├── filters.py
│   ├── formatters.py
│   ├── checkpoint.py
│   ├── generator.py
│   └── schemas.py
└── requirements.txt
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Input Data Requirements

### JSONL (recommended for large datasets)

One JSON object per line:

```json
{"id":"doc-1","title":"Doc A","source":"internal","content":"Domain text..."}
{"id":"doc-2","title":"Doc B","source":"internal","content":"More text..."}
```

### JSON

Supported root structures:
- List of objects: `[{...}, {...}]`
- Object with list under `data`, `records`, `items`, or `documents`
- Single object record

## Configure the Tool

Use `configs/default.yaml` as your baseline.

Important fields:
- `input.text_fields`: dot-path list of fields to extract text from
- `generation.task_types`: choose task mix
- `llm.base_url` and `llm.model`: point to your local inference server
- `output.format`: `alpaca`, `sharegpt`, or `openai_chat`
- `checkpoint.enabled`: keep on for long runs

## Usage

### 1) Validate config

```bash
python -m src.main validate-config --config configs/default.yaml
```

### 2) Generate synthetic SFT dataset

```bash
python -m src.main generate --config configs/default.yaml
```

### 3) Dataset statistics

```bash
python -m src.main stats --input output/sft_dataset.jsonl
```

### 4) Convert dataset format

```bash
python -m src.main convert --input output/sft_dataset.jsonl --output output/sft_sharegpt.jsonl --format sharegpt
```

## Resume Behavior

When `checkpoint.enabled: true`:
- Processed chunk IDs are saved every `checkpoint.save_every` chunks.
- If interrupted, rerun the same command with the same config to resume.
- Use `output.overwrite: true` to force a fresh run.

## Notes for Local Inference Backends

- The client uses OpenAI-compatible Chat Completions API.
- JSON mode is attempted first and falls back automatically if unsupported.
- Tune `llm.concurrency` based on your GPU/server throughput.
- For very large runs, prefer JSONL input and keep dedup/checkpoint enabled.

## Output Format Examples

### Alpaca

```json
{"instruction":"...","input":"...","output":"...","metadata":{"task_type":"qa"}}
```

### ShareGPT

```json
{"conversations":[{"from":"human","value":"..."},{"from":"gpt","value":"..."}],"metadata":{"task_type":"instruct"}}
```

### OpenAI Chat

```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}],"metadata":{"task_type":"summary"}}
```
