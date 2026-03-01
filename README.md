# Synthetic SFT Data Generator

General-purpose Python CLI tool to build high-diversity synthetic supervised fine-tuning (SFT) datasets from domain corpora using local OpenAI-compatible inference backends (vLLM, Ollama, llama.cpp).
It also supports running local Hugging Face model weights directly (including optional 4-bit loading).

## What Is New In This Version

- Fine-grained task taxonomy with subtype prompts:
  - QA: 10 subtypes
  - Instruction: 10 subtypes
  - Summary: 5 subtypes
  - Reasoning: 6 subtypes
  - Conversation: 2 subtypes
  - Creative: 2 subtypes
- Few-shot seed examples per subtype (`prompts/seeds/*.json`).
- Difficulty-aware generation (`beginner`, `intermediate`, `expert`).
- Advanced quality pipeline:
  - self-verification
  - self-refinement
  - LLM-as-judge
  - EvolInstruct complexity evolution
- Existing length and MinHash dedup filtering still applies after advanced quality stages.

## Project Layout

```text
synthetic-data-generator/
├── configs/
│   └── default.yaml
├── prompts/
│   ├── qa/*.j2
│   ├── instruct/*.j2
│   ├── summary/*.j2
│   ├── reasoning/*.j2
│   ├── conversation/*.j2
│   ├── creative/*.j2
│   ├── quality/*.j2
│   └── seeds/*.json
├── src/
│   ├── main.py
│   ├── config.py
│   ├── loader.py
│   ├── chunker.py
│   ├── client.py
│   ├── prompt_manager.py
│   ├── parser.py
│   ├── evol_instruct.py
│   ├── quality_pipeline.py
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

## Input Data

### JSONL (recommended)

```json
{"id":"doc-1","title":"Doc A","source":"internal","content":"Domain text..."}
{"id":"doc-2","title":"Doc B","source":"internal","content":"More text..."}
```

### JSON

Supported roots:
- list of objects
- object containing list under `data`, `records`, `items`, or `documents`
- single object

## Configuration Guide

Start from `configs/default.yaml`.

### Key Sections

- `input`: data path/format and text field extraction
- `llm`: backend selection (`openai_compatible` or `huggingface_local`)
- `generation`: task types, subtype sampling strategy, difficulty levels
- `quality`: length + dedup + optional minimum quality score
- `quality_pipeline`: advanced multi-stage filtering/refinement
- `checkpoint`: resumable long-running generation

### Example Advanced Settings

```yaml
generation:
  task_types: ["qa", "instruct", "summary", "reasoning", "conversation", "creative"]
  difficulty_levels: ["beginner", "intermediate", "expert"]
  subtype_selection: "random"   # random | round_robin | all
  subtypes_per_chunk: 2

quality_pipeline:
  self_verification:
    enabled: true
    similarity_threshold: 0.5
  self_refinement:
    enabled: true
    max_iterations: 1
  llm_judge:
    enabled: true
    min_score: 3.0
  evol_instruct:
    enabled: true
    strategies: ["deepen", "constrain", "concretize", "widen"]
```

### Hugging Face Local Weights (Qwen3 example)

```yaml
llm:
  backend: "huggingface_local"
  model: "Qwen/Qwen3-1.7B"
  hf_load_in_4bit: true
  hf_device_map: "auto"
  hf_torch_dtype: "float16"
  hf_enable_thinking: false
  temperature: 0.7
  top_p: 0.8
  top_k: 20
  max_tokens: 512
  concurrency: 1
```

Notes:
- Use `transformers>=4.51.0` for Qwen3 support.
- For strict JSON-formatted synthetic data, `hf_enable_thinking: false` is recommended.
- 4-bit loading requires compatible GPU/CUDA and bitsandbytes support.

## Prompt Authoring

- Generation templates:
  - `prompts/<task_type>/<subtype>.j2`
- Seed examples:
  - `prompts/seeds/<task_type>_<subtype>.json`
- Quality templates:
  - `prompts/quality/verify.j2`
  - `prompts/quality/judge.j2`
  - `prompts/quality/critique.j2`
  - `prompts/quality/refine.j2`
  - `prompts/quality/evolve.j2`

Template context variables available in generation prompts:
- `chunk_text`
- `metadata`
- `n_samples`
- `difficulty`
- `seed_examples`
- `doc_id`
- `chunk_id`

## Usage

### Validate config

```bash
python -m src.main validate-config --config configs/default.yaml
```

### Generate dataset

```bash
python -m src.main generate --config configs/default.yaml
```

### Dataset stats

```bash
python -m src.main stats --input output/sft_dataset.jsonl
```

### Convert format

```bash
python -m src.main convert --input output/sft_dataset.jsonl --output output/sft_sharegpt.jsonl --format sharegpt
```

## Resume Behavior

With `checkpoint.enabled: true`:
- progress is saved every `checkpoint.save_every` chunks
- rerunning the same config resumes from prior state
- set `output.overwrite: true` to start fresh

## Performance Notes

- `llm.concurrency` controls throughput and GPU load.
- Advanced quality pipeline increases quality but also increases token cost and latency.
- For large corpora, keep JSONL input, checkpointing, and dedup enabled.

## Output Format Examples

### Alpaca

```json
{"instruction":"...","input":"...","output":"...","metadata":{"task_type":"qa","subtype":"factual","difficulty":"beginner"}}
```

### ShareGPT

```json
{"conversations":[{"from":"human","value":"..."},{"from":"gpt","value":"..."}],"metadata":{"task_type":"conversation","subtype":"multi_turn"}}
```

### OpenAI Chat

```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}],"metadata":{"task_type":"summary","subtype":"technical"}}
```
