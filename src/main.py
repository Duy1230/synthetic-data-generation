"""CLI entrypoint for synthetic SFT data generation tooling."""

from __future__ import annotations

import asyncio
import json
import logging
from enum import Enum
from pathlib import Path

import typer
from rich import print as rprint

from src.config import AppConfig, LLMAutoPreference, LLMProvider, load_config
from src.formatters import convert_dataset, dataset_stats
from src.generator import generate_dataset
from src.schemas import OutputFormat

app = typer.Typer(help="Synthetic SFT data generator CLI.")


class ConvertInputFormatOption(str, Enum):
    AUTO = "auto"
    ALPACA = "alpaca"
    SHAREGPT = "sharegpt"
    OPENAI_CHAT = "openai_chat"
    OPEN_CHAT = "open_chat"


class LLMMethodOption(str, Enum):
    AUTO = "auto"
    OPENAI_COMPATIBLE = "openai_compatible"
    HF_TRANSFORMERS = "hf_transformers"


class LLMAutoPreferenceOption(str, Enum):
    OPENAI_COMPATIBLE = "openai_compatible"
    HF_TRANSFORMERS = "hf_transformers"


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _resolve_config_paths(config: AppConfig, config_path: Path) -> AppConfig:
    resolved_input = config.input.model_copy(
        update={"path": str(config.resolve_path(config.input.path, config_path))}
    )
    resolved_generation = config.generation.model_copy(
        update={"prompt_dir": str(config.resolve_path(config.generation.prompt_dir, config_path))}
    )
    resolved_output = config.output.model_copy(
        update={"path": str(config.resolve_path(config.output.path, config_path))}
    )
    resolved_checkpoint = config.checkpoint.model_copy(
        update={"dir": str(config.resolve_path(config.checkpoint.dir, config_path))}
    )

    return config.model_copy(
        update={
            "input": resolved_input,
            "generation": resolved_generation,
            "output": resolved_output,
            "checkpoint": resolved_checkpoint,
        }
    )


@app.command("generate")
def generate_command(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config file."),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
    llm_method: LLMMethodOption | None = typer.Option(
        None,
        "--llm-method",
        help="Override llm.provider for this run: auto, openai_compatible, hf_transformers.",
    ),
    llm_preference: LLMAutoPreferenceOption | None = typer.Option(
        None,
        "--llm-preference",
        help=(
            "When llm-method/provider is auto, choose preferred backend first: "
            "openai_compatible or hf_transformers."
        ),
    ),
) -> None:
    """Runs synthetic dataset generation pipeline."""
    _configure_logging(verbose=verbose)
    loaded_config = load_config(config)
    runtime_config = _resolve_config_paths(loaded_config, config_path=config)

    llm_updates: dict[str, object] = {}
    if llm_method is not None:
        llm_updates["provider"] = LLMProvider(llm_method.value)
    if llm_preference is not None:
        llm_updates["auto_preference"] = LLMAutoPreference(llm_preference.value)
    if llm_updates:
        runtime_config = runtime_config.model_copy(
            update={
                "llm": runtime_config.llm.model_copy(update=llm_updates),
            }
        )

    stats = asyncio.run(generate_dataset(runtime_config))
    rprint(
        "[green]Generation complete.[/green]\n"
        f"Processed chunks: {stats.processed_chunks}\n"
        f"Skipped chunks: {stats.skipped_chunks}\n"
        f"Generated samples: {stats.generated_samples}\n"
        f"Accepted samples: {stats.accepted_samples}\n"
        f"Filtered samples: {stats.filtered_samples}\n"
        f"Failed chunks: {stats.failed_chunks}"
    )


@app.command("validate-config")
def validate_config_command(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config file."),
) -> None:
    """Validates config file and prints resolved key paths."""
    loaded_config = load_config(config)
    runtime_config = _resolve_config_paths(loaded_config, config_path=config)
    rprint("[green]Config is valid.[/green]")
    rprint(
        json.dumps(
            {
                "input.path": runtime_config.input.path,
                "llm.provider": runtime_config.llm.provider,
                "llm.auto_preference": runtime_config.llm.auto_preference,
                "llm.model": runtime_config.llm.model,
                "generation.prompt_dir": runtime_config.generation.prompt_dir,
                "generation.task_types": runtime_config.generation.task_types,
                "generation.subtype_selection": runtime_config.generation.subtype_selection,
                "generation.subtypes_per_chunk": runtime_config.generation.subtypes_per_chunk,
                "generation.difficulty_levels": runtime_config.generation.difficulty_levels,
                "quality_pipeline.self_verification.enabled": runtime_config.quality_pipeline.self_verification.enabled,
                "quality_pipeline.self_refinement.enabled": runtime_config.quality_pipeline.self_refinement.enabled,
                "quality_pipeline.llm_judge.enabled": runtime_config.quality_pipeline.llm_judge.enabled,
                "quality_pipeline.evol_instruct.enabled": runtime_config.quality_pipeline.evol_instruct.enabled,
                "output.path": runtime_config.output.path,
                "output.file_type": runtime_config.output.file_type,
                "output.include_source": runtime_config.output.include_source,
                "output.include_source_context": runtime_config.output.include_source_context,
                "checkpoint.dir": runtime_config.checkpoint.dir,
                "run_hash": runtime_config.run_hash(),
            },
            indent=2,
        )
    )


@app.command("stats")
def stats_command(
    input_path: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Input dataset path (.jsonl or .json).",
    ),
) -> None:
    """Displays basic dataset statistics."""
    result = dataset_stats(input_path)
    rprint(json.dumps(result, indent=2))


@app.command("convert")
def convert_command(
    input_path: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Input dataset path (.jsonl or .json).",
    ),
    output_path: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Output dataset path (.jsonl or .json).",
    ),
    output_format: OutputFormat = typer.Option(..., "--format", "-f", help="Output format."),
    input_format: ConvertInputFormatOption = typer.Option(
        ConvertInputFormatOption.AUTO,
        "--input-format",
        help=(
            "Input format: auto, alpaca, sharegpt, openai_chat, or open_chat "
            "(legacy alias)."
        ),
    ),
) -> None:
    """Converts dataset from one format to another."""
    normalized_input_format: OutputFormat | None
    if input_format == ConvertInputFormatOption.AUTO:
        normalized_input_format = None
    else:
        normalized_input_format = OutputFormat(input_format.value)

    converted, skipped = convert_dataset(
        input_path=input_path,
        output_path=output_path,
        output_format=output_format,
        input_format=normalized_input_format,
    )
    rprint(
        "[green]Conversion complete.[/green]\n"
        f"Converted records: {converted}\n"
        f"Skipped records: {skipped}"
    )


if __name__ == "__main__":
    app()
