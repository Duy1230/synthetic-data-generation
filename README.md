# Synthetic SFT Data Generator

General-purpose Python CLI tool to build high-diversity synthetic supervised fine-tuning (SFT) datasets from domain corpora using local OpenAI-compatible inference backends (vLLM, Ollama, llama.cpp).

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
- Supports exporting datasets as `.jsonl` or `.json` (array).
- Includes per-sample source references for human review.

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

## Environment Compatibility

For reliable behavior across machines, use:

- Python: `3.10+` (recommended `3.11`)
- Pydantic: `2.x`
- Typer: `0.12+`
- Click: `8.1+`

If you replicate this project in a stricter enterprise image (older Python / older CLI stack), run:

```bash
python --version
python -m pip show pydantic typer click
```

Then align versions to `requirements.txt`.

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
- `llm`: model backend and inference settings
- `generation`: task types, subtype sampling strategy, difficulty levels
- `quality`: length + dedup + optional minimum quality score
- `quality_pipeline`: advanced multi-stage filtering/refinement
- `checkpoint`: resumable long-running generation

### Model Loading Modes

This tool supports three backend modes configured in YAML:

1. `auto` (recommended default)
   - Tries the preferred method first (`llm.auto_preference`), then falls back to the other.
   - Useful when the same config may run on different machines.
   - Example: prefer `openai_compatible`; if server is not reachable, fallback to `hf_transformers`.

2. `openai_compatible`
   - Uses an OpenAI-compatible endpoint (`vLLM`, `Ollama`, `SGLang`, etc.)
   - Set `llm.base_url` and `llm.model`

3. `hf_transformers`
   - Loads model directly from local checkpoint path or Hugging Face model ID
   - Set `llm.provider: "hf_transformers"` and `llm.model`
   - Example local checkpoint path:
     - Windows: `D:/models/Qwen3-1.7B`
     - Linux: `/models/Qwen3-1.7B`

Example:

```yaml
llm:
  provider: "auto"  # auto | openai_compatible | hf_transformers
  auto_preference: "hf_transformers"
  model: "D:/models/Qwen3-1.7B"
  base_url: "http://localhost:8000/v1"
  temperature: 0.7
  top_p: 0.8
  top_k: 20
  max_tokens: 2048
  concurrency: 1
  hf_device_map: "auto"
  hf_torch_dtype: "auto"
  hf_trust_remote_code: true
  hf_enable_thinking: false
  preflight_check: true
  preflight_timeout_seconds: 2.0
```

For Qwen3 checkpoints specifically, use `transformers>=4.51.0` and avoid greedy decoding for better stability.

## End-to-End Pipeline (Detailed)

1. **Load input corpus**
   - Reads JSON or JSONL with configurable text fields.
2. **Chunk documents**
   - Splits long content using overlap for better local context retention.
3. **Subtype scheduling**
   - Selects task subtypes per chunk using `random`, `round_robin`, or `all`.
4. **Difficulty assignment**
   - Cycles through `beginner`, `intermediate`, `expert`.
5. **Prompt rendering**
   - Uses subtype template + seed examples.
6. **Primary generation**
   - Calls model backend and parses structured JSON responses.
7. **Optional EvolInstruct**
   - Evolves instruction complexity (`deepen`, `constrain`, `concretize`, `widen`) and regenerates answer.
8. **Quality pipeline**
   - Self-verification -> self-refinement -> LLM judge scoring.
9. **Heuristic filtering**
   - Length rules, quality threshold, exact and near-duplicate filtering.
10. **Write output**
   - Exports in Alpaca / ShareGPT / OpenAI Chat formats, JSONL or JSON.
11. **Checkpointing**
   - Saves progress to resume interrupted long runs.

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

output:
  path: "output/sft_dataset.json"   # .jsonl or .json
  file_type: "auto"                 # auto | jsonl | json
  include_source: true
  include_source_context: true
```

### Complete Configuration Reference

The list below documents every field in `AppConfig` (`src/config.py`).  
Defaults shown are code defaults used when a field is omitted (your `configs/default.yaml` can intentionally override them).

#### `input`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `input.path` | `str` | required | Path to source domain data file. |
| `input.format` | `json \| jsonl` | `jsonl` | Input file format parser. |
| `input.text_fields` | `list[str]` | `["text"]` | Dot-path fields used to extract text (`content`, `content.body`, etc.). Must contain at least one non-empty entry. |
| `input.id_field` | `str \| null` | `null` | Optional source ID field. If missing, sequential IDs are assigned. |
| `input.metadata_fields` | `list[str]` | `[]` | Optional fields copied into sample metadata. |
| `input.encoding` | `str` | `utf-8` | File encoding used for input reading. |

#### `chunking`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `chunking.enabled` | `bool` | `true` | Enable chunk splitting. If `false`, each document is processed as one chunk. |
| `chunking.max_chunk_size` | `int` | `2000` | Maximum characters per chunk (must be `> 0`). |
| `chunking.overlap` | `int` | `200` | Character overlap between adjacent chunks (must be `>= 0` and `< max_chunk_size` when enabled). |

#### `llm`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `llm.provider` | `auto \| openai_compatible \| hf_transformers` | `auto` | Backend mode. `auto` tries preferred backend first then falls back. |
| `llm.auto_preference` | `openai_compatible \| hf_transformers` | `openai_compatible` | First backend to try when `llm.provider=auto`. |
| `llm.base_url` | `str` | `http://localhost:8000/v1` | OpenAI-compatible endpoint base URL (required for `openai_compatible` and `auto`). |
| `llm.api_key` | `str` | `not-needed` | API key for OpenAI-compatible endpoints (ignored by many local servers). |
| `llm.model` | `str` | required | Model ID or local model path (depending on provider). Must be non-empty. |
| `llm.temperature` | `float` | `0.7` | Sampling temperature (`0.0` to `2.0`). |
| `llm.top_p` | `float` | `0.95` | Nucleus sampling probability (`>0.0` and `<=1.0`). |
| `llm.top_k` | `int` | `20` | Top-k sampling (`>=0`; `0` may disable top-k on some backends). |
| `llm.max_tokens` | `int` | `2048` | Max generated tokens per request (`>0`). |
| `llm.concurrency` | `int` | `16` | Max concurrent generation requests (`>=1`). |
| `llm.timeout_seconds` | `int` | `120` | Request timeout in seconds (`>0`). |
| `llm.retries` | `int` | `3` | Retry attempts for transient backend failures (`>=0`). |
| `llm.json_mode` | `bool` | `true` | Requests structured JSON response mode when backend supports it. |
| `llm.hf_device_map` | `str` | `auto` | `transformers` `device_map` for HF backend. |
| `llm.hf_torch_dtype` | `auto \| float16 \| bfloat16 \| float32` | `auto` | Torch dtype for HF model loading. |
| `llm.hf_trust_remote_code` | `bool` | `true` | Pass-through to `transformers` remote code trust. |
| `llm.hf_cache_dir` | `str \| null` | `null` | Optional Hugging Face cache directory. |
| `llm.hf_enable_thinking` | `bool \| null` | `null` | Optional Qwen-style thinking toggle for chat template rendering. |
| `llm.preflight_check` | `bool` | `true` | Performs fast endpoint reachability check before OpenAI-compatible calls. |
| `llm.preflight_timeout_seconds` | `float` | `2.0` | Socket preflight timeout seconds (`>0.0`). |
| `llm.system_prompt` | `str` | `"You are an expert data generator..."` | Global system prompt prepended to generation calls. |

#### `generation`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `generation.task_types` | `list[TaskType]` | `["qa","instruct","summary","reasoning","conversation","creative"]` | Enabled top-level generation tasks. Deduplicated internally. Must not be empty. |
| `generation.samples_per_chunk` | `int` | `3` | Number of samples requested per task/subtype call (`>=1`). |
| `generation.prompt_dir` | `str` | `prompts` | Prompt root directory path. |
| `generation.difficulty_levels` | `list[Difficulty]` | `["beginner","intermediate","expert"]` | Difficulty cycle used during generation. Deduplicated internally. Must not be empty. |
| `generation.subtype_selection` | `random \| round_robin \| all` | `random` | Subtype scheduling strategy per chunk. |
| `generation.subtypes_per_chunk` | `int` | `2` | Number of subtypes selected per task when strategy is not `all` (`>=1`). |
| `generation.subtype_overrides` | `dict[TaskType, list[str]]` | `{}` | Optional allow-list of subtype names per task type. Empty names are removed. |

#### `output`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `output.format` | `alpaca \| sharegpt \| openai_chat \| open_chat` | `alpaca` | Target record format (`open_chat` is legacy alias normalized to `openai_chat`). |
| `output.path` | `str` | `output/sft_dataset.jsonl` | Output dataset file path. |
| `output.overwrite` | `bool` | `false` | Overwrite existing output/checkpoint state instead of resume behavior. |
| `output.file_type` | `auto \| jsonl \| json` | `auto` | Physical output container. `auto` infers from extension (`.json` -> json array, else jsonl). |
| `output.include_source` | `bool` | `true` | Include source object (`doc_id`, `chunk_id`, etc.) in output records. |
| `output.include_source_context` | `bool` | `true` | Include source chunk text inside source payload (if available). |

#### `quality`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `quality.min_instruction_length` | `int` | `10` | Minimum instruction length in characters (`>=0`). |
| `quality.min_response_length` | `int` | `50` | Minimum response length in characters (`>=0`). |
| `quality.max_response_length` | `int` | `4096` | Maximum response length in characters (`>0`, must be `>= min_response_length`). |
| `quality.dedup` | `bool` | `true` | Enables exact + near-duplicate filtering. |
| `quality.dedup_threshold` | `float` | `0.85` | Near-duplicate similarity threshold (`0.0` to `1.0`). |
| `quality.min_quality_score` | `float \| null` | `null` | Optional minimum judge score (`0.0` to `5.0`) required for acceptance. |

#### `quality_pipeline.self_verification`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `quality_pipeline.self_verification.enabled` | `bool` | `true` | Enables answer consistency verification stage. |
| `quality_pipeline.self_verification.similarity_threshold` | `float` | `0.5` | Minimum overlap score for verification pass (`0.0` to `1.0`). |
| `quality_pipeline.self_verification.apply_task_types` | `list[TaskType]` | `["qa","reasoning","conversation"]` | Task types that go through self-verification. |

#### `quality_pipeline.self_refinement`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `quality_pipeline.self_refinement.enabled` | `bool` | `false` | Enables critique-and-refine loop. |
| `quality_pipeline.self_refinement.max_iterations` | `int` | `1` | Refinement loop count (`1` to `3`). |

#### `quality_pipeline.llm_judge`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `quality_pipeline.llm_judge.enabled` | `bool` | `true` | Enables LLM judge scoring stage. |
| `quality_pipeline.llm_judge.min_score` | `float` | `3.0` | Minimum average judge score required (`0.0` to `5.0`). |

#### `quality_pipeline.evol_instruct`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `quality_pipeline.evol_instruct.enabled` | `bool` | `false` | Enables instruction evolution stage. |
| `quality_pipeline.evol_instruct.strategies` | `list[deepen\|constrain\|concretize\|widen]` | `["deepen","constrain","concretize","widen"]` | Evolution strategies pool. Deduplicated internally. Must not be empty. |
| `quality_pipeline.evol_instruct.apply_task_types` | `list[TaskType]` | `["instruct","reasoning","creative"]` | Task types eligible for evolution. |

#### `checkpoint`

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `checkpoint.enabled` | `bool` | `true` | Enables checkpoint save/load for resumable generation. |
| `checkpoint.dir` | `str` | `.checkpoints` | Directory where checkpoint state files are written. |
| `checkpoint.save_every` | `int` | `100` | Save checkpoint every N processed chunks (`>=1`). |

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

Override method for one run (without editing YAML):

```bash
python -m src.main generate --config configs/default.yaml --llm-method hf_transformers
```

Auto mode with explicit preference:

```bash
python -m src.main generate --config configs/default.yaml --llm-method auto --llm-preference openai_compatible
```

Set `output.path` to `.json` (or `output.file_type: "json"`) if you want one JSON array file.

### Dataset stats

```bash
python -m src.main stats --input output/sft_dataset.jsonl
```

### Convert format

```bash
python -m src.main convert --input output/sft_dataset.jsonl --output output/sft_sharegpt.jsonl --format sharegpt
```

Supported `--format` values:
- `alpaca`
- `sharegpt`
- `openai_chat`
- `open_chat` (legacy alias, normalized internally to `openai_chat`)

## Resume Behavior

With `checkpoint.enabled: true`:
- progress is saved every `checkpoint.save_every` chunks
- rerunning the same config resumes from prior state
- set `output.overwrite: true` to start fresh

## Performance Notes

- `llm.concurrency` controls throughput and GPU load.
- Advanced quality pipeline increases quality but also increases token cost and latency.
- For large corpora, keep JSONL input, checkpointing, and dedup enabled.

## Troubleshooting

### Runtime error: `type not yet supported: typing.Literal[...]`

If this appears on another machine (often from Typer/Click parsing CLI option types), the cause is typically a compatibility issue with `Literal`-typed CLI args in that environment.

This project now uses `Enum` for categorical options (task types, formats, provider modes, strategies, file types, dtypes), which is more robust across Python/Typer/Click versions.

If you still hit issues:

1. Upgrade the CLI stack:
   ```bash
   python -m pip install -U typer click
   ```
2. Reinstall pinned deps:
   ```bash
   python -m pip install -r requirements.txt --upgrade
   ```
3. Verify format values:
   - Use `openai_chat` (preferred) or `open_chat` (legacy alias).

### Config validates locally but fails on another machine

- Check absolute/relative paths (`input.path`, `generation.prompt_dir`, `output.path`).
- Ensure encoding is correct (`input.encoding`).
- Confirm model backend settings match available runtime (`llm.provider`, `llm.base_url`, `llm.model`).

### It tries localhost server even when I want local HF

- Set one of:
  - `llm.provider: "hf_transformers"` in config, or
  - run with `--llm-method hf_transformers`.
- If you use `llm.provider: "auto"`, configure `llm.auto_preference`.
- With `preflight_check: true`, unreachable OpenAI-compatible endpoint fails fast and auto mode will fallback.

### Long runs stop midway

- Keep `checkpoint.enabled: true`.
- Rerun the same `generate` command and config to resume.
- Use `output.overwrite: true` only when starting fresh.

## Output Format Examples

### Alpaca

```json
{"instruction":"...","input":"...","output":"...","source":{"doc_id":"...","chunk_id":"...","context":"..."},"metadata":{"task_type":"qa","subtype":"factual","difficulty":"beginner"}}
```

### ShareGPT

```json
{"conversations":[{"from":"human","value":"..."},{"from":"gpt","value":"..."}],"metadata":{"task_type":"conversation","subtype":"multi_turn"}}
```

### OpenAI Chat

```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}],"metadata":{"task_type":"summary","subtype":"technical"}}
```
