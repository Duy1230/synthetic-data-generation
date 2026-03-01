"""CLI entrypoint for synthetic SFT data generation tooling."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import cast

import typer
from rich import print as rprint

from src.config import AppConfig, load_config
from src.formatters import convert_dataset, dataset_stats
from src.generator import generate_dataset
from src.schemas import OutputFormat

app = typer.Typer(help="Synthetic SFT data generator CLI.")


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
) -> None:
    """Runs synthetic dataset generation pipeline."""
    _configure_logging(verbose=verbose)
    loaded_config = load_config(config)
    runtime_config = _resolve_config_paths(loaded_config, config_path=config)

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
                "llm.backend": runtime_config.llm.backend,
                "llm.model": runtime_config.llm.model,
                "llm.hf_model_path": runtime_config.llm.hf_model_path,
                "llm.hf_load_in_4bit": runtime_config.llm.hf_load_in_4bit,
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
                "checkpoint.dir": runtime_config.checkpoint.dir,
                "run_hash": runtime_config.run_hash(),
            },
            indent=2,
        )
    )


@app.command("stats")
def stats_command(
    input_path: Path = typer.Option(..., "--input", "-i", help="Input JSONL dataset path."),
) -> None:
    """Displays basic dataset statistics."""
    result = dataset_stats(input_path)
    rprint(json.dumps(result, indent=2))


@app.command("convert")
def convert_command(
    input_path: Path = typer.Option(..., "--input", "-i", help="Input JSONL dataset path."),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output JSONL dataset path."),
    output_format: str = typer.Option(..., "--format", "-f", help="Output format."),
    input_format: str = typer.Option(
        "auto",
        "--input-format",
        help="Input format: auto, alpaca, sharegpt, or openai_chat.",
    ),
) -> None:
    """Converts dataset from one format to another."""
    normalized_input_format: OutputFormat | None
    if input_format == "auto":
        normalized_input_format = None
    elif input_format in {"alpaca", "sharegpt", "openai_chat"}:
        normalized_input_format = cast(OutputFormat, input_format)
    else:
        raise typer.BadParameter(
            "Invalid --input-format. Use one of: auto, alpaca, sharegpt, openai_chat."
        )

    normalized_output_format: OutputFormat
    if output_format in {"alpaca", "sharegpt", "openai_chat"}:
        normalized_output_format = cast(OutputFormat, output_format)
    else:
        raise typer.BadParameter(
            "Invalid --format. Use one of: alpaca, sharegpt, openai_chat."
        )

    converted, skipped = convert_dataset(
        input_path=input_path,
        output_path=output_path,
        output_format=normalized_output_format,
        input_format=normalized_input_format,
    )
    rprint(
        "[green]Conversion complete.[/green]\n"
        f"Converted records: {converted}\n"
        f"Skipped records: {skipped}"
    )


if __name__ == "__main__":
    app()
